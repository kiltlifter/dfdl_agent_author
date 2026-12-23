"""dfdl_agent_author — Apache Daffodil DFDL schema authoring agent."""

from __future__ import annotations


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint delegating to ``agent.cli.main``."""
    from agent.cli import main as cli_main

    return cli_main(argv)


__all__ = ["main"]
