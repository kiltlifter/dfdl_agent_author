"""LangChain indexing and hybrid retrieval over data/processed/rag_corpus.jsonl.

Separates Apache Daffodil TDML records into two distinct retrieval collections:
  1. ``idiom_example`` — valid DFDL schema idioms paired with positive and
     non-SDE negative TDML cases (for the Build DeepAgent).
  2. ``sde_antipattern`` — Schema Definition Error (SDE) cases paired with
     triggering schema snippets and expected Daffodil diagnostics (for the
     Review Critic and compile-error repair).

Supports FAISS dense retrieval (with any LangChain ``Embeddings`` provider,
including local OpenAI-compatible/Ollama endpoints), BM25 lexical retrieval
(ideal for exact ``dfdl:*`` property names and SDE strings), and Reciprocal
Rank Fusion (RRF) hybrid search.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
from typing import Any, Literal, Sequence

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from daffodil.tdml_parser import EmbeddedSchema, TDMLSuiteRecord, TDMLTestCase

CollectionType = Literal["idiom_example", "sde_antipattern"]

_TOKEN_RE = re.compile(r"[A-Za-z0-9_:%.-]+")


# ---------------------------------------------------------------------------
# 1. Corpus Loading & Document Construction
# ---------------------------------------------------------------------------


def load_rag_corpus(corpus_path: Path | str) -> list[TDMLSuiteRecord]:
    """Load ``TDMLSuiteRecord`` entries from ``data/processed/rag_corpus.jsonl``."""
    path = Path(corpus_path)
    records: list[TDMLSuiteRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(TDMLSuiteRecord.model_validate_json(stripped))
    return records


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 15].rstrip() + "\n... [truncated]"


def _format_case_content(
    suite: TDMLSuiteRecord,
    case: TDMLTestCase,
    embedded_by_name: dict[str, EmbeddedSchema],
    *,
    max_schema_chars: int = 3500,
    max_infoset_chars: int = 1200,
) -> str:
    """Render a TDML test case + its schema context into a retrieval-friendly block."""
    collection: CollectionType = "sde_antipattern" if case.is_sde_test else "idiom_example"
    lines: list[str] = [
        f"Collection: {collection}",
        f"Suite: {suite.suite_id} (spec_section={suite.spec_section})",
        f"Test Case: {case.name} ({case.case_type}, polarity={case.polarity}, roundTrip={case.round_trip})",
    ]
    if case.description:
        lines.append(f"Description: {case.description}")
    if case.root:
        lines.append(f"Root Element: {case.root}")
    if case.representations:
        lines.append(f"Representations: {', '.join(case.representations)}")

    if case.model and case.model in embedded_by_name:
        schema_xml = _truncate(embedded_by_name[case.model].xml, max_schema_chars)
        lines.append(f"\nEmbedded Schema ({case.model}):\n{schema_xml}")
    elif case.model:
        lines.append(f"External Schema Model: {case.model}")

    if case.document_parts:
        lines.append("\nInput Document Parts:")
        for part in case.document_parts[:4]:
            snippet = _truncate(part.content.strip(), 300)
            lines.append(f"  - type={part.part_type}: {snippet}")

    if case.expected_infoset_xml and case.polarity == "positive":
        lines.append(
            f"\nExpected Infoset:\n{_truncate(case.expected_infoset_xml, max_infoset_chars)}"
        )

    if case.expected_errors:
        lines.append("\nExpected Errors:")
        for err in case.expected_errors:
            lines.append(f"  - {err}")

    if case.expected_validation_errors:
        lines.append("\nExpected Validation Errors:")
        for err in case.expected_validation_errors:
            lines.append(f"  - {err}")

    if case.expected_warnings:
        lines.append("\nExpected Warnings:")
        for warn in case.expected_warnings:
            lines.append(f"  - {warn}")

    return "\n".join(lines)


def build_documents(
    suites: Sequence[TDMLSuiteRecord],
    *,
    max_schema_chars: int = 3500,
    max_infoset_chars: int = 1200,
) -> tuple[list[Document], list[Document]]:
    """Split parsed suites into ``(idiom_docs, sde_antipattern_docs)``."""
    idiom_docs: list[Document] = []
    sde_docs: list[Document] = []

    for suite in suites:
        embedded_by_name = {s.name: s for s in suite.embedded_schemas if s.name}

        for case in suite.test_cases:
            collection: CollectionType = (
                "sde_antipattern" if case.is_sde_test else "idiom_example"
            )
            doc_id = f"{suite.suite_id}::{case.name}"
            page_content = _format_case_content(
                suite,
                case,
                embedded_by_name,
                max_schema_chars=max_schema_chars,
                max_infoset_chars=max_infoset_chars,
            )
            metadata: dict[str, Any] = {
                "doc_id": doc_id,
                "collection": collection,
                "suite_id": suite.suite_id,
                "suite_name": suite.suite_name,
                "case_name": case.name,
                "case_type": case.case_type,
                "polarity": case.polarity,
                "is_sde_test": case.is_sde_test,
                "spec_section": suite.spec_section,
                "round_trip": case.round_trip,
                "representations": case.representations,
                "has_embedded_schema": bool(case.model and case.model in embedded_by_name),
                "model": case.model or "",
            }
            doc = Document(page_content=page_content, metadata=metadata)
            if collection == "sde_antipattern":
                sde_docs.append(doc)
            else:
                idiom_docs.append(doc)

    return idiom_docs, sde_docs


# ---------------------------------------------------------------------------
# 2. Zero-Dependency BM25 Index + Metadata Filter + RRF Hybrid Fusion
# ---------------------------------------------------------------------------


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def _matches_filters(doc: Document, filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        if expected is None:
            continue
        actual = doc.metadata.get(key)
        if isinstance(actual, list):
            if expected not in actual:
                return False
        elif actual != expected:
            return False
    return True


class _BM25Collection:
    """Lightweight Okapi BM25 index over LangChain Documents for exact DFDL terms."""

    def __init__(
        self, docs: list[Document], *, k1: float = 1.5, b: float = 0.75
    ) -> None:
        self.docs = docs
        self.k1 = k1
        self.b = b
        self._doc_tokens: list[list[str]] = [_tokenize(d.page_content) for d in docs]
        self._doc_lens: list[int] = [len(toks) for toks in self._doc_tokens]
        self._avg_len: float = (
            sum(self._doc_lens) / len(self._doc_lens) if self._doc_lens else 0.0
        )

        df: dict[str, int] = defaultdict(int)
        self._tfs: list[dict[str, int]] = []
        for toks in self._doc_tokens:
            tf: dict[str, int] = defaultdict(int)
            for t in toks:
                tf[t] += 1
            self._tfs.append(dict(tf))
            for t in tf:
                df[t] += 1

        n_docs = len(docs)
        self._idf: dict[str, float] = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def search(
        self,
        query: str,
        *,
        k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[Document]:
        if not self.docs:
            return []
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        scored: list[tuple[float, int]] = []
        for idx, doc in enumerate(self.docs):
            if not _matches_filters(doc, filters):
                continue
            tf = self._tfs[idx]
            dl = self._doc_lens[idx]
            denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / (self._avg_len or 1.0)))
            score = 0.0
            for qt in q_tokens:
                freq = tf.get(qt, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(qt, 0.0)
                score += idf * ((freq * (self.k1 + 1.0)) / (freq + denom_norm))
            if score > 0.0:
                scored.append((score, idx))

        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [self.docs[idx] for _, idx in scored[:k]]


def rrf_merge(
    ranked_lists: Sequence[Sequence[Document]],
    *,
    k: int = 5,
    rrf_k: int = 60,
) -> list[Document]:
    """Merge multiple ranked Document lists using Reciprocal Rank Fusion."""
    scores: dict[str, float] = defaultdict(float)
    by_id: dict[str, Document] = {}

    for docs in ranked_lists:
        for rank, doc in enumerate(docs, start=1):
            doc_id = str(doc.metadata.get("doc_id") or id(doc))
            scores[doc_id] += 1.0 / (rrf_k + rank)
            by_id.setdefault(doc_id, doc)

    ordered_ids = sorted(scores.keys(), key=lambda d: (-scores[d], d))
    return [by_id[doc_id] for doc_id in ordered_ids[:k]]


# ---------------------------------------------------------------------------
# 3. DFDLKnowledgeBase (Dual-Collection Hybrid Index + Persistence)
# ---------------------------------------------------------------------------


class DFDLKnowledgeBase:
    """Dual-collection RAG index over ``rag_corpus.jsonl``.

    Maintains separate indices for ``idiom_example`` and ``sde_antipattern``.
    Uses FAISS dense retrieval + BM25 hybrid fusion when ``embeddings`` is
    provided, or falls back cleanly to BM25-only lexical retrieval when
    ``embeddings=None``.
    """

    def __init__(
        self,
        idiom_docs: list[Document],
        sde_docs: list[Document],
        *,
        embeddings: Embeddings | None = None,
        idiom_vs: Any | None = None,
        sde_vs: Any | None = None,
    ) -> None:
        self.idiom_docs = idiom_docs
        self.sde_docs = sde_docs
        self.embeddings = embeddings
        self._bm25: dict[CollectionType, _BM25Collection] = {
            "idiom_example": _BM25Collection(idiom_docs),
            "sde_antipattern": _BM25Collection(sde_docs),
        }
        self._vectorstores: dict[CollectionType, Any] = {
            "idiom_example": idiom_vs,
            "sde_antipattern": sde_vs,
        }

    @classmethod
    def from_corpus(
        cls,
        corpus_path: Path | str,
        *,
        embeddings: Embeddings | None = None,
        max_schema_chars: int = 3500,
    ) -> DFDLKnowledgeBase:
        """Build a ``DFDLKnowledgeBase`` directly from ``rag_corpus.jsonl``."""
        suites = load_rag_corpus(corpus_path)
        idiom_docs, sde_docs = build_documents(suites, max_schema_chars=max_schema_chars)

        idiom_vs = None
        sde_vs = None
        if embeddings is not None:
            from langchain_community.vectorstores import FAISS

            if idiom_docs:
                idiom_vs = FAISS.from_documents(idiom_docs, embeddings)
            if sde_docs:
                sde_vs = FAISS.from_documents(sde_docs, embeddings)

        return cls(
            idiom_docs,
            sde_docs,
            embeddings=embeddings,
            idiom_vs=idiom_vs,
            sde_vs=sde_vs,
        )

    def save(self, index_dir: Path | str) -> None:
        """Persist document payloads and optional FAISS indices under ``data/index/``."""
        root = Path(index_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)

        for name, docs in (
            ("idiom_example", self.idiom_docs),
            ("sde_antipattern", self.sde_docs),
        ):
            payload_path = root / f"{name}_docs.jsonl"
            with payload_path.open("w", encoding="utf-8") as fh:
                for d in docs:
                    fh.write(
                        json.dumps(
                            {"page_content": d.page_content, "metadata": d.metadata},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            vs = self._vectorstores[name]  # type: ignore[index]
            if vs is not None:
                vs.save_local(str(root / f"{name}_faiss"))

    @classmethod
    def load(
        cls,
        index_dir: Path | str,
        *,
        embeddings: Embeddings | None = None,
    ) -> DFDLKnowledgeBase:
        """Load a persisted ``DFDLKnowledgeBase`` from ``data/index/``."""
        root = Path(index_dir).resolve()

        def _load_docs(name: str) -> list[Document]:
            p = root / f"{name}_docs.jsonl"
            if not p.exists():
                return []
            out: list[Document] = []
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if stripped:
                        obj = json.loads(stripped)
                        out.append(
                            Document(
                                page_content=obj["page_content"],
                                metadata=obj["metadata"],
                            )
                        )
            return out

        idiom_docs = _load_docs("idiom_example")
        sde_docs = _load_docs("sde_antipattern")

        idiom_vs = None
        sde_vs = None
        if embeddings is not None:
            from langchain_community.vectorstores import FAISS

            idiom_faiss = root / "idiom_example_faiss"
            sde_faiss = root / "sde_antipattern_faiss"
            if idiom_faiss.is_dir():
                idiom_vs = FAISS.load_local(
                    str(idiom_faiss), embeddings, allow_dangerous_deserialization=True
                )
            if sde_faiss.is_dir():
                sde_vs = FAISS.load_local(
                    str(sde_faiss), embeddings, allow_dangerous_deserialization=True
                )

        return cls(
            idiom_docs,
            sde_docs,
            embeddings=embeddings,
            idiom_vs=idiom_vs,
            sde_vs=sde_vs,
        )

    def search(
        self,
        collection: CollectionType,
        query: str,
        *,
        k: int = 4,
        spec_section: str | None = None,
        representation: str | None = None,
        polarity: Literal["positive", "negative"] | None = None,
    ) -> list[Document]:
        """Search a single collection using hybrid (FAISS + BM25) or BM25-only."""
        filters: dict[str, Any] = {
            "spec_section": spec_section.lower() if spec_section else None,
            "representations": representation.lower() if representation else None,
            "polarity": polarity,
        }
        fetch_k = max(k * 3, 12)
        ranked_lists: list[list[Document]] = []

        bm25_hits = self._bm25[collection].search(query, k=fetch_k, filters=filters)
        if bm25_hits:
            ranked_lists.append(bm25_hits)

        vs = self._vectorstores.get(collection)
        if vs is not None:
            raw_vec_hits = vs.similarity_search(query, k=fetch_k)
            filtered_vec = [d for d in raw_vec_hits if _matches_filters(d, filters)]
            if filtered_vec:
                ranked_lists.append(filtered_vec)

        if not ranked_lists:
            return []
        if len(ranked_lists) == 1:
            return ranked_lists[0][:k]
        return rrf_merge(ranked_lists, k=k)

    def search_idioms(
        self,
        query: str,
        *,
        k: int = 4,
        spec_section: str | None = None,
        representation: str | None = None,
        polarity: Literal["positive", "negative"] | None = None,
    ) -> list[Document]:
        """Retrieve valid DFDL idiom & positive/negative TDML examples."""
        return self.search(
            "idiom_example",
            query,
            k=k,
            spec_section=spec_section,
            representation=representation,
            polarity=polarity,
        )

    def search_sde_antipatterns(
        self,
        error_query: str,
        *,
        k: int = 4,
        spec_section: str | None = None,
    ) -> list[Document]:
        """Retrieve Daffodil Schema Definition Error (SDE) anti-pattern examples."""
        return self.search(
            "sde_antipattern",
            error_query,
            k=k,
            spec_section=spec_section,
        )


# ---------------------------------------------------------------------------
# 4. LangChain Tool Factories for DeepAgents / LangGraph Nodes
# ---------------------------------------------------------------------------


class _IdiomSearchInput(BaseModel):
    query: str = Field(
        description="DFDL feature, property, or format pattern to look up (e.g. 'binary bitfield lengthKind explicit')."
    )
    spec_section: str | None = Field(
        default=None,
        description="Optional DFDL spec section filter (e.g. 'section05', 'section07', 'layers').",
    )
    representation: Literal["binary", "bits", "text", "file"] | None = Field(
        default=None,
        description="Optional data representation filter.",
    )
    polarity: Literal["positive", "negative"] | None = Field(
        default=None,
        description="Optional filter for positive vs. negative TDML examples.",
    )
    k: int = Field(default=4, ge=1, le=10, description="Number of examples to return.")


class _SDESearchInput(BaseModel):
    error_query: str = Field(
        description="Exact Daffodil Schema Definition Error message or property name to diagnose."
    )
    spec_section: str | None = Field(
        default=None,
        description="Optional DFDL spec section filter.",
    )
    k: int = Field(default=4, ge=1, le=10, description="Number of anti-patterns to return.")


def _format_tool_results(docs: list[Document], empty_msg: str) -> str:
    if not docs:
        return empty_msg
    blocks: list[str] = []
    for idx, doc in enumerate(docs, start=1):
        blocks.append(f"--- Match {idx} ({doc.metadata.get('doc_id', 'unknown')}) ---\n{doc.page_content}")
    return "\n\n".join(blocks)


def create_rag_tools(kb: DFDLKnowledgeBase) -> list[BaseTool]:
    """Build LangChain tools bound to ``kb`` for DeepAgents Build & Review nodes."""

    def _run_idiom_search(
        query: str,
        spec_section: str | None = None,
        representation: Literal["binary", "bits", "text", "file"] | None = None,
        polarity: Literal["positive", "negative"] | None = None,
        k: int = 4,
    ) -> str:
        docs = kb.search_idioms(
            query,
            k=k,
            spec_section=spec_section,
            representation=representation,
            polarity=polarity,
        )
        return _format_tool_results(docs, "No matching DFDL idiom examples found.")

    def _run_sde_search(
        error_query: str,
        spec_section: str | None = None,
        k: int = 4,
    ) -> str:
        docs = kb.search_sde_antipatterns(
            error_query,
            k=k,
            spec_section=spec_section,
        )
        return _format_tool_results(docs, "No matching Daffodil SDE anti-patterns found.")

    return [
        StructuredTool.from_function(
            func=_run_idiom_search,
            name="search_dfdl_idioms",
            description=(
                "Search verified Apache Daffodil TDML idiom examples (valid DFDL schemas "
                "with positive and non-SDE negative test cases). Use when authoring schemas "
                "or writing TDML tests."
            ),
            args_schema=_IdiomSearchInput,
        ),
        StructuredTool.from_function(
            func=_run_sde_search,
            name="search_sde_antipatterns",
            description=(
                "Search Apache Daffodil Schema Definition Error (SDE) anti-patterns. "
                "Use when diagnosing or fixing compile-time SDE diagnostics."
            ),
            args_schema=_SDESearchInput,
        ),
    ]


# ---------------------------------------------------------------------------
# 5. CLI Entry Point (BM25-only build/query out of the box)
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build or query the DFDL dual-collection RAG index from rag_corpus.jsonl."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build_p = sub.add_parser("build", help="Build and save BM25 document index under data/index.")
    build_p.add_argument("--corpus", type=Path, default=Path("data/processed/rag_corpus.jsonl"))
    build_p.add_argument("--index-dir", type=Path, default=Path("data/index"))

    query_p = sub.add_parser("query", help="Query a saved index.")
    query_p.add_argument("text", type=str)
    query_p.add_argument(
        "--collection",
        choices=("idiom_example", "sde_antipattern"),
        default="idiom_example",
    )
    query_p.add_argument("--index-dir", type=Path, default=Path("data/index"))
    query_p.add_argument("-k", type=int, default=3)

    args = parser.parse_args(argv)

    if args.command == "build":
        kb = DFDLKnowledgeBase.from_corpus(args.corpus, embeddings=None)
        kb.save(args.index_dir)
        print(
            json.dumps(
                {
                    "index_dir": str(args.index_dir.resolve()),
                    "idiom_docs": len(kb.idiom_docs),
                    "sde_antipattern_docs": len(kb.sde_docs),
                },
                indent=2,
            )
        )
        return 0

    kb = DFDLKnowledgeBase.load(args.index_dir, embeddings=None)
    docs = kb.search(args.collection, args.text, k=args.k)
    print(_format_tool_results(docs, "No matches."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())