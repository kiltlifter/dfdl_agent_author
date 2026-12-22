"""Held-out evaluation dataset builder and TDML oracle materializer for dfdl_agent_author.

Converts ``data/processed/eval_heldout.jsonl`` into leak-free ``EvalTask``
prompts (stripping ground-truth schemas) and materializes hidden oracle
``.tdml`` suites pointing ``model="..."`` at an agent's generated ``.dfdl.xsd``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Sequence

from lxml import etree
from pydantic import BaseModel, Field

from daffodil.tdml_parser import TDMLSuiteRecord, TDMLTestCase


class EvalTask(BaseModel):
    """Single offline evaluation benchmark task derived from a held-out TDML suite."""

    task_id: str
    suite_id: str
    source_tdml_path: str
    spec_section: str = "other"
    root_element: str | None = None
    spec_prompt: str
    visible_sample_inputs: list[str] = Field(default_factory=list)
    heldout_positive_cases: list[str] = Field(default_factory=list)
    heldout_negative_cases: list[str] = Field(default_factory=list)
    roundtrip_cases: list[str] = Field(default_factory=list)

    @property
    def all_oracle_cases(self) -> list[str]:
        return [*self.heldout_positive_cases, *self.heldout_negative_cases]


_SLUG_RE = re.compile(r"[^A-Za-z0-9_]+")


def _slugify(suite_id: str) -> str:
    stem = suite_id.removesuffix(".tdml")
    return _SLUG_RE.sub("__", stem).strip("_") or "task"


def _localname(elem: etree._Element) -> str:
    if not isinstance(elem.tag, str):
        return ""
    return etree.QName(elem.tag).localname


def _format_sample_input(case: TDMLTestCase) -> str:
    parts_desc: list[str] = []
    for part in case.document_parts[:3]:
        content = part.content.strip()
        if len(content) > 200:
            content = content[:197] + "..."
        parts_desc.append(f"[{part.part_type}] {content}")
    joined = " + ".join(parts_desc) if parts_desc else "(empty)"
    return f"{case.name}: {joined}"


def _pick_primary_root(cases: Sequence[TDMLTestCase]) -> str | None:
    counts: dict[str, int] = {}
    for c in cases:
        if c.root:
            counts[c.root] = counts.get(c.root, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]


def build_eval_task(
    suite: TDMLSuiteRecord,
    *,
    max_visible_samples: int = 2,
) -> EvalTask | None:
    """Create a leak-free ``EvalTask`` from one held-out ``TDMLSuiteRecord``.

    Returns ``None`` if the suite has no positive cases.
    """
    positives = [c for c in suite.test_cases if c.polarity == "positive"]
    non_sde_negatives = [
        c for c in suite.test_cases if c.polarity == "negative" and not c.is_sde_test
    ]
    if not positives:
        return None

    root_elem = _pick_primary_root(positives)
    visible_cases = positives[:max_visible_samples]
    visible_samples = [_format_sample_input(c) for c in visible_cases]

    reps = sorted({r for c in positives for r in c.representations})
    prompt_lines: list[str] = [
        f"Author an Apache Daffodil DFDL schema (.dfdl.xsd) for the '{suite.suite_name}' format.",
        f"DFDL specification area: {suite.spec_section}.",
    ]
    if suite.description:
        prompt_lines.append(f"Format overview: {suite.description}")
    if root_elem:
        prompt_lines.append(f"Primary root element name: {root_elem}")
    if reps:
        prompt_lines.append(f"Data representations: {', '.join(reps)}")

    prompt_lines.append("\nExpected valid infoset examples (do not hardcode literal values):")
    for vc in visible_cases:
        desc = f" — {vc.description}" if vc.description else ""
        prompt_lines.append(f"- Example '{vc.name}'{desc}")
        if vc.expected_infoset_xml:
            snippet = vc.expected_infoset_xml.strip()
            if len(snippet) > 800:
                snippet = snippet[:785] + "\n... [truncated]"
            prompt_lines.append(f"  Infoset:\n{snippet}")

    if non_sde_negatives:
        prompt_lines.append(
            "\nNegative constraints (schema must reject malformed inputs such as):"
        )
        for nc in non_sde_negatives[:5]:
            hint = nc.description or ", ".join(nc.expected_errors[:2]) or nc.name
            prompt_lines.append(f"- {hint}")

    roundtrip_names = [
        c.name
        for c in positives
        if c.case_type == "parser" and c.round_trip.lower() != "none"
    ]

    return EvalTask(
        task_id=_slugify(suite.suite_id),
        suite_id=suite.suite_id,
        source_tdml_path=suite.source_path,
        spec_section=suite.spec_section,
        root_element=root_elem,
        spec_prompt="\n".join(prompt_lines),
        visible_sample_inputs=visible_samples,
        heldout_positive_cases=[c.name for c in positives],
        heldout_negative_cases=[c.name for c in non_sde_negatives],
        roundtrip_cases=roundtrip_names,
    )


def load_heldout_suites(heldout_jsonl: Path | str) -> list[TDMLSuiteRecord]:
    """Load held-out ``TDMLSuiteRecord`` entries from ``eval_heldout.jsonl``."""
    suites: list[TDMLSuiteRecord] = []
    with Path(heldout_jsonl).open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                suites.append(TDMLSuiteRecord.model_validate_json(stripped))
    return suites


def build_eval_dataset(
    heldout_jsonl: Path | str,
    *,
    limit: int | None = None,
    require_negatives: bool = False,
    max_visible_samples: int = 2,
) -> list[EvalTask]:
    """Build a list of ``EvalTask`` benchmarks from ``data/processed/eval_heldout.jsonl``."""
    suites = load_heldout_suites(heldout_jsonl)
    tasks: list[EvalTask] = []
    for suite in suites:
        task = build_eval_task(suite, max_visible_samples=max_visible_samples)
        if task is None:
            continue
        if require_negatives and not task.heldout_negative_cases:
            continue
        tasks.append(task)
        if limit is not None and len(tasks) >= limit:
            break
    return tasks


def write_eval_tasks(tasks: Sequence[EvalTask], output_path: Path | str) -> None:
    """Persist ``EvalTask`` records to JSONL."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for task in tasks:
            fh.write(json.dumps(task.model_dump(mode="json"), ensure_ascii=False) + "\n")


def load_eval_tasks(tasks_jsonl: Path | str) -> list[EvalTask]:
    """Load ``EvalTask`` records from JSONL."""
    tasks: list[EvalTask] = []
    with Path(tasks_jsonl).open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                tasks.append(EvalTask.model_validate_json(stripped))
    return tasks


def materialize_oracle_tdml(
    task: EvalTask,
    agent_schema_path: Path | str,
    output_tdml_path: Path | str,
) -> Path:
    """Create a hidden oracle ``.tdml`` wired to the agent's generated ``.dfdl.xsd``.

    Strips all ground-truth ``<tdml:defineSchema>`` blocks from the original
    held-out ``.tdml`` file, removes SDE-only cases not in ``task.all_oracle_cases``,
    and rewrites every remaining test case's ``model`` attribute to point to
    ``agent_schema_path``.
    """
    source_path = Path(task.source_tdml_path).resolve()
    schema_resolved = Path(agent_schema_path).resolve()
    out_path = Path(output_tdml_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    parser = etree.XMLParser(remove_comments=False, resolve_entities=False, huge_tree=True)
    tree = etree.parse(str(source_path), parser)
    root = tree.getroot()

    allowed_cases = set(task.all_oracle_cases)
    to_remove: list[etree._Element] = []

    for child in root:
        if not isinstance(child.tag, str):
            continue
        local = _localname(child)
        if local == "defineSchema":
            to_remove.append(child)
        elif local in ("parserTestCase", "unparserTestCase"):
            case_name = (child.get("name") or "").strip()
            if allowed_cases and case_name not in allowed_cases:
                to_remove.append(child)
            else:
                child.set("model", str(schema_resolved))

    for elem in to_remove:
        root.remove(elem)

    tree.write(
        str(out_path),
        encoding="utf-8",
        xml_declaration=True,
        pretty_print=True,
    )
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build offline EvalTask JSONL from data/processed/eval_heldout.jsonl."
    )
    parser.add_argument(
        "--heldout",
        type=Path,
        default=Path("data/processed/eval_heldout.jsonl"),
        help="Input held-out TDML JSONL (default: data/processed/eval_heldout.jsonl).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/processed/eval_tasks.jsonl"),
        help="Output EvalTask JSONL path (default: data/processed/eval_tasks.jsonl).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on task count.")
    parser.add_argument(
        "--require-negatives",
        action="store_true",
        help="Only include suites that have at least one non-SDE negative test case.",
    )
    args = parser.parse_args(argv)

    tasks = build_eval_dataset(
        args.heldout,
        limit=args.limit,
        require_negatives=args.require_negatives,
    )
    write_eval_tasks(tasks, args.out)
    print(
        json.dumps(
            {
                "tasks_written": len(tasks),
                "output_path": str(args.out.resolve()),
                "total_positive_cases": sum(len(t.heldout_positive_cases) for t in tasks),
                "total_negative_cases": sum(len(t.heldout_negative_cases) for t in tasks),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())