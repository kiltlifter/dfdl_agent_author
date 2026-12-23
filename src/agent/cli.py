"""Minimal CLI entrypoint for running the dfdl_agent_author LangGraph workflow.

Loads defaults from ``.env`` (including LangSmith tracing, model endpoints,
``DFDL_SKILLS``, and ``DFDL_DOCS_DIRS``) and supports importing Agent Skills
via repeatable ``--skill`` flags and reference specification directories via
repeatable ``--docs-dir`` flags.

Examples:
    # Using defaults from .env + importing reference docs & skills
    PYTHONPATH=src python -m agent.cli \
        --spec-file specs/header.md \
        --docs-dir ./specs/icd_pdfs/ \
        --root-element Header \
        --skill ./skills/

    # Inline spec with multiple reference doc directories
    PYTHONPATH=src python -m agent.cli \
        --spec "Author a DFDL schema matching the PacketHeader ICD tables" \
        --docs-dir ./docs/icd \
        --docs-dir ./docs/html_spec \
        --builder-model google_genai:gemini-2.5-flash
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.types import Command

from agent.checkpointer import SqliteCheckpointSaver
from agent.config import build_run_config, configure_environment
from agent.graph import build_dfdl_graph, make_initial_state
from daffodil.rag import DFDLKnowledgeBase


_LANGCHAIN_PROVIDER_PREFIXES = frozenset(
    {
        "google_genai",
        "google_vertexai",
        "anthropic",
        "openai",
        "azure_openai",
        "bedrock",
        "bedrock_converse",
        "cohere",
        "mistralai",
        "groq",
        "ollama",
        "deepseek",
        "xai",
    }
)

_PROVIDER_PACKAGES: dict[str, tuple[str, str]] = {
    "google_genai": ("langchain_google_genai", "langchain-google-genai"),
    "google_vertexai": ("langchain_google_vertexai", "langchain-google-vertexai"),
    "anthropic": ("langchain_anthropic", "langchain-anthropic"),
    "openai": ("langchain_openai", "langchain-openai"),
    "ollama": ("langchain_ollama", "langchain-ollama"),
}


def _has_provider_prefix(model_name: str) -> bool:
    """Return True if ``model_name`` uses an explicit LangChain ``provider:model`` prefix."""
    prefix, sep, _ = model_name.partition(":")
    return bool(sep) and prefix in _LANGCHAIN_PROVIDER_PREFIXES


def _ensure_provider_package(model_name: str) -> None:
    """Raise a clear installation error if the provider integration package is missing."""
    prefix, sep, _ = model_name.partition(":")
    if not sep or prefix not in _PROVIDER_PACKAGES:
        return
    module_name, dist_name = _PROVIDER_PACKAGES[prefix]
    if importlib.util.find_spec(module_name) is None:
        raise SystemExit(
            f"Error: model {model_name!r} requires '{dist_name}', which is not installed. "
            f"Install it with: uv add {dist_name}"
        )


def create_chat_model(
    model_name: str,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.0,
) -> BaseChatModel:
    """Instantiate a local OpenAI-compatible or cloud LangChain chat model."""
    if base_url and not _has_provider_prefix(model_name):
        from langchain_openai import ChatOpenAI

        resolved_key = api_key or os.environ.get("OPENAI_API_KEY") or "local-not-needed"
        return ChatOpenAI(
            model=model_name,
            base_url=base_url,
            api_key=resolved_key,
            temperature=temperature,
        )

    _ensure_provider_package(model_name)

    from langchain.chat_models import init_chat_model

    kwargs: dict[str, Any] = {"temperature": temperature}
    if api_key:
        kwargs["api_key"] = api_key
    try:
        return init_chat_model(model_name, **kwargs)
    except ImportError as exc:
        prefix, sep, _ = model_name.partition(":")
        if sep and prefix in _PROVIDER_PACKAGES:
            _, dist_name = _PROVIDER_PACKAGES[prefix]
            raise SystemExit(
                f"Error: model {model_name!r} requires '{dist_name}', which is not installed. "
                f"Install it with: uv add {dist_name}"
            ) from exc
        raise


def load_knowledge_base(
    index_dir: Path,
    corpus_path: Path,
) -> DFDLKnowledgeBase:
    """Load persisted RAG index from ``index_dir``, or build on the fly from ``corpus_path``."""
    if (index_dir / "idiom_example_docs.jsonl").is_file():
        return DFDLKnowledgeBase.load(index_dir, embeddings=None)
    if corpus_path.is_file():
        print(
            f"[info] Index not found at {index_dir}; loading BM25 KB from {corpus_path}",
            file=sys.stderr,
        )
        return DFDLKnowledgeBase.from_corpus(corpus_path, embeddings=None)
    print(
        "[warn] No RAG index or rag_corpus.jsonl found; running with empty knowledge base.",
        file=sys.stderr,
    )
    return DFDLKnowledgeBase([], [])


def _prompt_hitl_decision(interrupt_payload: Any) -> dict[str, Any]:
    """Prompt the operator in the terminal when LangGraph pauses via ``interrupt()``."""
    if isinstance(interrupt_payload, dict) and interrupt_payload.get("kind") == "spec_sample_conflict":
        print("\n=== Suspected Spec vs. Sample Data Conflict (HITL Pause) ===", file=sys.stderr)
        print(interrupt_payload.get("message", ""), file=sys.stderr)
        reason = interrupt_payload.get("sample_mismatch_reason") or ""
        if reason:
            print(f"\nReviewer diagnosis:\n  {reason}", file=sys.stderr)
        flagged = interrupt_payload.get("flagged_paths") or []
        failing = interrupt_payload.get("failing_samples") or []
        for sample in failing:
            path_str = sample.get("input_path", "?")
            size_str = (
                f" ({sample['size_bytes']} bytes)"
                if sample.get("size_bytes") is not None
                else ""
            )
            print(f"\nFailing sample: {path_str}{size_str}", file=sys.stderr)
            if sample.get("error"):
                print(f"  Error: {sample['error']}", file=sys.stderr)
            if sample.get("hex_preview"):
                print(str(sample["hex_preview"]), file=sys.stderr)
        choice = input(
            "\nAction ([i]gnore mismatched sample(s) / [g]uidance to adapt schema / "
            "[r]etry as schema bug / [q]uit): "
        ).strip().lower()
        if choice in ("i", "ignore"):
            return {"action": "ignore", "paths": flagged}
        if choice in ("g", "guidance"):
            guidance = input("Guidance (e.g., 'strip 4-byte header' or 'captures are v7'): ").strip()
            return {"action": "guidance", "guidance": guidance}
        if choice in ("q", "quit", "abort"):
            return {"action": "abort"}
        guidance = input("Optional guidance for retry (press Enter to skip): ").strip()
        return {"action": "retry", "guidance": guidance}

    if isinstance(interrupt_payload, dict) and interrupt_payload.get("kind") == "budget_exceeded":
        print("\n=== Review Budget Exceeded (HITL Pause) ===", file=sys.stderr)
        print(interrupt_payload.get("message", ""), file=sys.stderr)
        files = interrupt_payload.get("schema_files") or []
        if files:
            print(f"Schema files: {', '.join(files)}", file=sys.stderr)
        actual_schema = int(interrupt_payload.get("actual_schema_chars") or 0)
        budget_schema = int(interrupt_payload.get("review_max_schema_chars") or 0)
        actual_tdml = int(interrupt_payload.get("actual_tdml_chars") or 0)
        budget_tdml = int(interrupt_payload.get("review_max_tdml_chars") or 0)
        print(
            f"Schema size: {actual_schema:,} chars (budget: {budget_schema:,})",
            file=sys.stderr,
        )
        print(
            f"TDML size:   {actual_tdml:,} chars (budget: {budget_tdml:,})",
            file=sys.stderr,
        )
        choice = input(
            "Action ([e]xpand to fit full files / [c]ontinue truncated / [q]uit): "
        ).strip().lower()
        if choice in ("e", "expand"):
            return {
                "action": "expand",
                "review_max_schema_chars": max(budget_schema, actual_schema),
                "review_max_tdml_chars": max(budget_tdml, actual_tdml),
            }
        if choice in ("q", "quit", "abort"):
            return {"action": "abort"}
        return {"action": "continue"}

    print("\n=== Human-in-the-Loop Pause ===", file=sys.stderr)
    if isinstance(interrupt_payload, dict):
        print(interrupt_payload.get("message", ""), file=sys.stderr)
        failed = interrupt_payload.get("last_failed_cases") or []
        if failed:
            print(f"Failed cases: {', '.join(failed)}", file=sys.stderr)
        feedback = interrupt_payload.get("review_feedback") or ""
        if feedback:
            print(f"Last review:\n{feedback}\n", file=sys.stderr)
    else:
        print(str(interrupt_payload), file=sys.stderr)

    choice = input("Action ([r]etry with guidance / [a]pprove with override / [q]uit): ").strip().lower()
    if choice in ("a", "approve"):
        reason = input(
            "Optional override reason (e.g., 'sample capture invalid', Enter to skip): "
        ).strip()
        return {"action": "approve", "override_reason": reason}
    if choice in ("r", "retry"):
        guidance = input("Guidance for next Build iteration: ").strip()
        return {"action": "retry", "guidance": guidance, "extra_iterations": 2}
    return {"action": "abort"}


def _resolve_non_interactive_decision(payload: Any) -> dict[str, Any]:
    """Return the deterministic non-interactive HITL decision for ``payload``."""
    if isinstance(payload, dict) and payload.get("kind") == "budget_exceeded":
        print(
            "[warn] Review artifact budget exceeded "
            f"(schema={payload.get('actual_schema_chars')}/{payload.get('review_max_schema_chars')}, "
            f"tdml={payload.get('actual_tdml_chars')}/{payload.get('review_max_tdml_chars')}); "
            "continuing with truncated excerpts in --non-interactive mode.",
            file=sys.stderr,
        )
        return {"action": "continue"}
    if isinstance(payload, dict) and payload.get("kind") == "spec_sample_conflict":
        print(
            "[warn] Suspected spec-vs-sample conflict "
            f"(samples={payload.get('flagged_paths')}, "
            f"reason={payload.get('sample_mismatch_reason')}); "
            "continuing normal iteration in --non-interactive mode.",
            file=sys.stderr,
        )
        return {"action": "retry"}
    return {"action": "abort"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the dfdl_agent_author LangGraph + DeepAgents pipeline."
    )
    spec_group = parser.add_mutually_exclusive_group(required=False)
    spec_group.add_argument("--spec", type=str, help="Inline format specification text.")
    spec_group.add_argument("--spec-file", type=Path, help="Path to a format spec file.")
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help=(
            "Resume a paused or interrupted run from <build_dir>/.checkpoints.sqlite "
            "using its persisted LangGraph checkpoint state."
        ),
    )
    parser.add_argument(
        "--thread-id",
        type=str,
        default=None,
        help="Optional explicit LangGraph thread_id (used for checkpointing / --resume).",
    )

    parser.add_argument(
        "--docs-dir",
        dest="docs_dirs",
        action="append",
        type=Path,
        default=[],
        help=(
            "Read-only reference spec directory containing PDF/DOCX/HTML/MD/TXT/CSV/JSON/XML "
            "files (repeatable; merges with DFDL_DOCS_DIRS in .env)."
        ),
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Path to .env file to load before execution (default: .env).",
    )
    parser.add_argument(
        "--skill",
        dest="skills",
        action="append",
        type=Path,
        default=[],
        help=(
            "Skill directory, parent skills folder, or SKILL.md path to import into "
            "Deep Agents (repeatable; merges with DFDL_SKILLS in .env)."
        ),
    )
    parser.add_argument(
        "--sample",
        action="append",
        default=[],
        help="Sample input string (repeatable).",
    )
    parser.add_argument("--root-element", type=str, default=None, help="DFDL root element name.")
    parser.add_argument(
        "--test-data-dir",
        dest="test_data_dirs",
        action="append",
        type=Path,
        default=[],
        help=(
            "Directory of raw .bin/.dat/.txt sample files to smoke-test inside test_node "
            "(repeatable; merges with DFDL_TEST_DATA_DIRS in .env)."
        ),
    )
    parser.add_argument(
        "--roundtrip-test-data",
        action="store_true",
        help="Also run daffodil unparse and byte-compare round-trip output (or set DFDL_TEST_DATA_ROUNDTRIP=true in .env).",
    )
    parser.add_argument(
        "--locked-tdml",
        action="append",
        type=Path,
        default=[],
        help="Read-only TDML test suite to enforce and hash-verify (repeatable).",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=None,
        help="Ephemeral build directory (default: build/run_<UTC_timestamp>).",
    )
    parser.add_argument("--max-iterations", type=int, default=5)
    parser.add_argument(
        "--max-build-calls",
        type=int,
        default=None,
        help=(
            "Max LLM calls allowed inside a single Build turn via ModelCallLimitMiddleware "
            "(falls back to DFDL_MAX_BUILD_CALLS or 30)."
        ),
    )
    parser.add_argument("--daffodil-bin", type=str, default=None)
    parser.add_argument("--index-dir", type=Path, default=Path("data/index"))
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/rag_corpus.jsonl"))

    parser.add_argument(
        "--builder-model",
        type=str,
        default=None,
        help="Model name for Build DeepAgent (falls back to DFDL_BUILDER_MODEL in .env).",
    )
    parser.add_argument(
        "--critic-model",
        type=str,
        default=None,
        help="Optional separate Review Critic model (falls back to DFDL_CRITIC_MODEL or builder).",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="OpenAI-compatible base URL (falls back to DFDL_BASE_URL / OPENAI_BASE_URL).",
    )
    parser.add_argument(
        "--critic-base-url",
        type=str,
        default=None,
        help=(
            "Optional separate OpenAI-compatible base URL for the Review Critic "
            "(falls back to DFDL_CRITIC_BASE_URL; ignored when --critic-model uses a "
            "cloud provider prefix like google_genai:...)."
        ),
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Optional API key (falls back to provider env var or dummy key for local --base-url).",
    )
    parser.add_argument(
        "--critic-api-key",
        type=str,
        default=None,
        help="Optional separate API key for the Review Critic model.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)

    parser.add_argument(
        "--langsmith-project",
        type=str,
        default=None,
        help="Override LANGSMITH_PROJECT for this run.",
    )
    parser.add_argument(
        "--no-tracing",
        action="store_true",
        help="Disable LangSmith tracing for this run even if enabled in .env.",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help=(
            "Never block on HITL prompts (continues truncated on budget prompt, warns and "
            "retries on spec-vs-sample conflict, aborts on max-iterations pause)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    settings = configure_environment(
        env_file=args.env_file,
        langsmith_project=args.langsmith_project,
        enable_tracing=False if args.no_tracing else None,
    )

    builder_model_name = args.builder_model or settings.builder_model
    if not builder_model_name:
        raise SystemExit(
            "Error: specify --builder-model or set DFDL_BUILDER_MODEL in .env."
        )

    if not args.resume and not (args.spec or args.spec_file):
        raise SystemExit("Error: specify --spec, --spec-file, or --resume <build_dir>.")

    critic_model_name = args.critic_model or settings.critic_model or builder_model_name
    base_url = args.base_url or settings.base_url
    critic_explicit_base_url = args.critic_base_url or settings.critic_base_url
    daffodil_bin = args.daffodil_bin or settings.daffodil_bin
    max_build_calls = args.max_build_calls or settings.max_build_model_calls

    # Merge .env DFDL_SKILLS and CLI --skill flags (deduplicated, preserving order)
    merged_skills: list[str] = list(
        dict.fromkeys([*settings.skill_paths, *(str(p) for p in args.skills)])
    )
    # Merge .env DFDL_DOCS_DIRS and CLI --docs-dir flags (deduplicated, preserving order)
    merged_docs_dirs: list[str] = list(
        dict.fromkeys([*settings.docs_dirs, *(str(p) for p in args.docs_dirs)])
    )
    # Merge .env DFDL_TEST_DATA_DIRS and CLI --test-data-dir flags
    merged_test_data_dirs: list[str] = list(
        dict.fromkeys([*settings.test_data_dirs, *(str(p) for p in args.test_data_dirs)])
    )
    test_data_roundtrip = args.roundtrip_test_data or settings.test_data_roundtrip

    if settings.langsmith_tracing:
        print(
            f"[info] LangSmith tracing enabled (project={settings.langsmith_project})",
            file=sys.stderr,
        )
    if merged_skills:
        print(
            f"[info] Importing Deep Agents skills from: {', '.join(merged_skills)}",
            file=sys.stderr,
        )
    if merged_docs_dirs:
        print(
            f"[info] Indexing reference documents from: {', '.join(merged_docs_dirs)}",
            file=sys.stderr,
        )
    if merged_test_data_dirs:
        print(
            f"[info] Smoke-testing raw sample files from: {', '.join(merged_test_data_dirs)} "
            f"(roundtrip={test_data_roundtrip})",
            file=sys.stderr,
        )

    run_id = args.thread_id or datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    build_dir = args.resume or args.build_dir or (Path("build") / run_id)
    checkpoint_db = Path(build_dir) / ".checkpoints.sqlite"

    if args.resume and not checkpoint_db.is_file():
        raise SystemExit(
            f"Error: no checkpoint database found at {checkpoint_db}. "
            "Pass --spec / --spec-file with --build-dir to start a new run in that folder."
        )

    kb = load_knowledge_base(args.index_dir, args.corpus)

    builder_base_url = None if _has_provider_prefix(builder_model_name) else base_url
    if critic_explicit_base_url:
        critic_base_url: str | None = critic_explicit_base_url
        critic_api_key: str | None = args.critic_api_key
    elif _has_provider_prefix(critic_model_name):
        critic_base_url = None
        critic_api_key = args.critic_api_key
    else:
        critic_base_url = base_url
        critic_api_key = args.critic_api_key or args.api_key

    builder_llm = create_chat_model(
        builder_model_name,
        base_url=builder_base_url,
        api_key=args.api_key,
        temperature=args.temperature,
    )
    critic_llm = create_chat_model(
        critic_model_name,
        base_url=critic_base_url,
        api_key=critic_api_key,
        temperature=0.0,
    )

    with SqliteCheckpointSaver(checkpoint_db) as checkpointer:
        graph = build_dfdl_graph(
            builder_model=builder_llm,
            critic_model=critic_llm,
            kb=kb,
            skill_paths=merged_skills or None,
            docs_dirs=merged_docs_dirs or None,
            daffodil_bin=daffodil_bin,
            max_build_model_calls=max_build_calls,
            checkpointer=checkpointer,
        )

        if args.resume:
            resolved_thread_id = args.thread_id or checkpointer.get_latest_thread_id()
            if not resolved_thread_id:
                raise SystemExit(
                    f"Error: checkpoint database {checkpoint_db} contains no saved threads."
                )
            run_id = resolved_thread_id
            print(
                f"[info] Resuming checkpoint thread={run_id} from {checkpoint_db}",
                file=sys.stderr,
            )
            config = build_run_config(
                thread_id=run_id,
                run_name=f"dfdl_author:{args.root_element or 'resume'}",
                tags=["cli", "resume", builder_model_name],
                metadata={
                    "run_id": run_id,
                    "build_dir": str(Path(build_dir).resolve()),
                    "resumed": True,
                },
            )
            snapshot = graph.get_state(config)
            pending_payload: Any = None
            for task in getattr(snapshot, "tasks", ()) or ():
                interrupts = getattr(task, "interrupts", ()) or ()
                if interrupts:
                    pending_payload = getattr(interrupts[0], "value", interrupts[0])
                    break
            if pending_payload is not None:
                decision = (
                    _resolve_non_interactive_decision(pending_payload)
                    if args.non_interactive
                    else _prompt_hitl_decision(pending_payload)
                )
                result: dict[str, Any] = graph.invoke(Command(resume=decision), config=config)
            elif getattr(snapshot, "next", ()):
                result = graph.invoke(None, config=config)
            else:
                print(
                    f"[info] Thread {run_id} is already at a terminal state.",
                    file=sys.stderr,
                )
                result = dict(getattr(snapshot, "values", {}) or {})
        else:
            spec_text = (
                args.spec_file.read_text(encoding="utf-8") if args.spec_file else args.spec
            )
            init_state = make_initial_state(
                spec_text=spec_text,
                build_dir=build_dir,
                sample_inputs=args.sample,
                root_element=args.root_element,
                docs_dirs=merged_docs_dirs,
                test_data_dirs=merged_test_data_dirs,
                test_data_roundtrip=test_data_roundtrip,
                locked_tdml_paths=args.locked_tdml,
                max_iterations=args.max_iterations,
            )
            config = build_run_config(
                thread_id=run_id,
                run_name=f"dfdl_author:{args.root_element or 'schema'}",
                tags=["cli", builder_model_name],
                metadata={
                    "run_id": run_id,
                    "build_dir": str(Path(build_dir).resolve()),
                    "root_element": args.root_element,
                    "builder_model": builder_model_name,
                    "critic_model": critic_model_name,
                    "max_build_model_calls": max_build_calls,
                    "skills": merged_skills,
                    "docs_dirs": merged_docs_dirs,
                    "test_data_dirs": merged_test_data_dirs,
                    "test_data_roundtrip": test_data_roundtrip,
                },
            )
            result = graph.invoke(init_state, config=config)

        while "__interrupt__" in result and result["__interrupt__"]:
            interrupt_obj = result["__interrupt__"][0]
            payload = getattr(interrupt_obj, "value", interrupt_obj)
            if args.non_interactive:
                decision = _resolve_non_interactive_decision(payload)
            else:
                decision = _prompt_hitl_decision(payload)
            result = graph.invoke(Command(resume=decision), config=config)

    status = result.get("status")
    summary = {
        "status": status,
        "thread_id": run_id,
        "iteration": result.get("iteration"),
        "build_dir": result.get("build_dir"),
        "schema_path": result.get("schema_path"),
        "tdml_path": result.get("tdml_path"),
        "automated_checks_passed": bool(result.get("automated_checks_passed", status == "approved")),
        "human_override": bool(result.get("human_override", status == "approved_with_override")),
        "override_reason": result.get("override_reason"),
        "ignored_sample_paths": result.get("ignored_sample_paths", []),
        "skills_loaded": merged_skills,
        "docs_dirs": merged_docs_dirs,
        "test_data_dirs": merged_test_data_dirs,
        "sample_smoke_total": len(result.get("sample_smoke_reports") or []),
        "sample_smoke_passed": sum(
            1
            for r in (result.get("sample_smoke_reports") or [])
            if r.get("parse_success")
            and (not r.get("roundtrip_checked") or r.get("roundtrip_matched"))
        ),
        "last_failed_cases": result.get("last_failed_cases", []),
        "review_feedback": result.get("review_feedback", ""),
        "langsmith_project": settings.langsmith_project if settings.langsmith_tracing else None,
    }
    print(json.dumps(summary, indent=2))
    if status == "approved":
        return 0
    if status == "approved_with_override":
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())