"""Environment (.env) loading and LangSmith tracing configuration for dfdl_agent_author."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_path_list(name: str) -> list[str]:
    raw = os.environ.get(name)
    if not raw:
        return []
    # Support comma-separated or os.pathsep-separated paths
    parts = [p.strip() for chunk in raw.split(",") for p in chunk.split(os.pathsep)]
    return [p for p in parts if p]


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
        return val if val > 0 else default
    except ValueError:
        return default


class AppSettings(BaseModel):
    """Resolved runtime settings loaded from ``.env`` and process environment."""

    env_file_loaded: str | None = None
    langsmith_tracing: bool = False
    langsmith_api_key_set: bool = False
    langsmith_project: str = "dfdl-agent-author"
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    builder_model: str | None = None
    critic_model: str | None = None
    base_url: str | None = None
    critic_base_url: str | None = None
    daffodil_bin: str = "daffodil"
    skill_paths: list[str] = Field(default_factory=list)
    docs_dirs: list[str] = Field(default_factory=list)
    test_data_dirs: list[str] = Field(default_factory=list)
    test_data_roundtrip: bool = False
    max_build_model_calls: int = 30


def configure_environment(
    env_file: Path | str | None = Path(".env"),
    *,
    langsmith_project: str | None = None,
    enable_tracing: bool | None = None,
    override_env: bool = False,
) -> AppSettings:
    """Load ``.env`` variables and configure LangSmith tracing env vars.

    Precedence: explicit function arguments > existing shell env > ``.env`` file.
    """
    loaded_path: str | None = None
    if env_file is not None:
        candidate = Path(env_file)
        if candidate.is_file():
            load_dotenv(dotenv_path=candidate, override=override_env)
            loaded_path = str(candidate.resolve())
    else:
        load_dotenv(override=override_env)

    # Support both modern LANGSMITH_* and legacy LANGCHAIN_* variables
    api_key = os.environ.get("LANGSMITH_API_KEY") or os.environ.get("LANGCHAIN_API_KEY")
    if api_key:
        os.environ.setdefault("LANGSMITH_API_KEY", api_key)

    project = (
        langsmith_project
        or os.environ.get("LANGSMITH_PROJECT")
        or os.environ.get("LANGCHAIN_PROJECT")
        or "dfdl-agent-author"
    )
    endpoint = (
        os.environ.get("LANGSMITH_ENDPOINT")
        or os.environ.get("LANGCHAIN_ENDPOINT")
        or "https://api.smith.langchain.com"
    )

    if enable_tracing is not None:
        tracing = enable_tracing
    else:
        tracing = _env_bool("LANGSMITH_TRACING") or _env_bool("LANGCHAIN_TRACING_V2")

    if tracing:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_PROJECT"] = project
        os.environ["LANGCHAIN_PROJECT"] = project
        os.environ["LANGSMITH_ENDPOINT"] = endpoint
    elif enable_tracing is False:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"

    return AppSettings(
        env_file_loaded=loaded_path,
        langsmith_tracing=tracing,
        langsmith_api_key_set=bool(api_key),
        langsmith_project=project,
        langsmith_endpoint=endpoint,
        builder_model=os.environ.get("DFDL_BUILDER_MODEL"),
        critic_model=os.environ.get("DFDL_CRITIC_MODEL"),
        base_url=os.environ.get("DFDL_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
        critic_base_url=os.environ.get("DFDL_CRITIC_BASE_URL"),
        daffodil_bin=os.environ.get("DAFFODIL_BIN", "daffodil"),
        skill_paths=_env_path_list("DFDL_SKILLS"),
        docs_dirs=_env_path_list("DFDL_DOCS_DIRS"),
        test_data_dirs=_env_path_list("DFDL_TEST_DATA_DIRS"),
        test_data_roundtrip=_env_bool("DFDL_TEST_DATA_ROUNDTRIP"),
        max_build_model_calls=_env_int("DFDL_MAX_BUILD_CALLS", 30),
    )


def build_run_config(
    thread_id: str,
    *,
    run_name: str = "dfdl_agent_author",
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a LangGraph ``RunnableConfig`` enriched with LangSmith trace metadata."""
    merged_tags = ["dfdl_agent_author", *(tags or [])]
    return {
        "configurable": {"thread_id": thread_id},
        "run_name": run_name,
        "tags": list(dict.fromkeys(merged_tags)),
        "metadata": dict(metadata or {}),
    }