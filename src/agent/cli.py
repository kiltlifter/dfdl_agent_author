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
import json
import os
from pathlib import Path
import sys
from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.types import Command

from agent.config import build_run_config, configure_environment
from agent.graph import build_dfdl_graph, make_initial_state
from daffodil.rag import DFDLKnowledgeBase


def create_chat_model(
    model_name: str,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.0,
) -> BaseChatModel:
    """Instantiate a local OpenAI-compatible or cloud LangChain chat model."""
    if base_url:
        from langchain_openai import ChatOpenAI

        resolved_key = api_key or os.environ.get("OPENAI_API_KEY") or "local-not-needed"
        return ChatOpenAI(
            model=model_name,
            base_url=base_url,
            api_key=resolved_key,
            temperature=temperature,
        )

    from langchain.chat_models import init_chat_model

    kwargs: dict[str, Any] = {"temperature": temperature}
    if api_key:
        kwargs["api_key"] = api_key
    return init_chat_model(model_name, **kwargs)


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
    """Prompt the operator in the terminal when LangGraph pauses at ``hitl_node``."""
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

    choice = input("Action ([r]etry with guidance / [a]pprove / [q]uit): ").strip().lower()
    if choice in ("a", "approve"):
        return {"action": "approve"}
    if choice in ("r", "retry"):
        guidance = input("Guidance for next Build iteration: ").strip()
        return {"action": "retry", "guidance": guidance, "extra_iterations": 2}
    return {"action": "abort"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the dfdl_agent_author LangGraph + DeepAgents pipeline."
    )
    spec_group = parser.add_mutually_exclusive_group(required=True)
    spec_group.add_argument("--spec", type=str, help="Inline format specification text.")
    spec_group.add_argument("--spec-file", type=Path, help="Path to a format spec file.")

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
        "--api-key",
        type=str,
        default=None,
        help="Optional API key (falls back to provider env var or dummy key for local --base-url).",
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
        help="Abort automatically instead of prompting if HITL interrupt is triggered.",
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

    critic_model_name = args.critic_model or settings.critic_model or builder_model_name
    base_url = args.base_url or settings.base_url
    daffodil_bin = args.daffodil_bin or settings.daffodil_bin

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

    spec_text = (
        args.spec_file.read_text(encoding="utf-8") if args.spec_file else args.spec
    )
    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    build_dir = args.build_dir or (Path("build") / run_id)

    kb = load_knowledge_base(args.index_dir, args.corpus)

    builder_llm = create_chat_model(
        builder_model_name,
        base_url=base_url,
        api_key=args.api_key,
        temperature=args.temperature,
    )
    critic_llm = create_chat_model(
        critic_model_name,
        base_url=base_url,
        api_key=args.api_key,
        temperature=0.0,
    )

    graph = build_dfdl_graph(
        builder_model=builder_llm,
        critic_model=critic_llm,
        kb=kb,
        skill_paths=merged_skills or None,
        docs_dirs=merged_docs_dirs or None,
        daffodil_bin=daffodil_bin,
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
            "skills": merged_skills,
            "docs_dirs": merged_docs_dirs,
            "test_data_dirs": merged_test_data_dirs,
            "test_data_roundtrip": test_data_roundtrip,
        },
    )
    result: dict[str, Any] = graph.invoke(init_state, config=config)

    while "__interrupt__" in result and result["__interrupt__"]:
        interrupt_obj = result["__interrupt__"][0]
        payload = getattr(interrupt_obj, "value", interrupt_obj)
        if args.non_interactive:
            decision = {"action": "abort"}
        else:
            decision = _prompt_hitl_decision(payload)
        result = graph.invoke(Command(resume=decision), config=config)

    summary = {
        "status": result.get("status"),
        "iteration": result.get("iteration"),
        "build_dir": result.get("build_dir"),
        "schema_path": result.get("schema_path"),
        "tdml_path": result.get("tdml_path"),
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
    return 0 if result.get("status") == "approved" else 1


if __name__ == "__main__":
    raise SystemExit(main())