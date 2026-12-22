# System Architecture — `dfdl_agent_author`

`dfdl_agent_author` separates **agentic schema authoring** (LLM-driven) from **deterministic compiler verification and anti-reward-hacking guardrails** (pure Python + Apache Daffodil CLI). Every run executes inside an isolated ephemeral `build/<run_id>/` directory so generated artifacts never pollute the repository or mutate read-only reference specs and locked test suites.

## High-Level Execution Flow

```mermaid
flowchart TD
    Start(["CLI / Eval Harness"]) --> Config["config.py (.env + LangSmith)"]
    Config --> Build["build_node (DeepAgents Harness)"]

    subgraph BuildTools["Scoped Build Tools"]
        FS["build_dir File Tools"]
        DafTools["Interactive Daffodil CLI Tools"]
        DocTools["Read-Only Reference Doc Tools"]
        RAG["Dual-Collection DFDL RAG"]
        Skills["Virtual /skills/ StateBackend"]
    end

    Build <--> BuildTools
    Build --> Test["test_node (Deterministic DaffodilRunner)"]
    Test --> Review["review_node (Guardrails + LLM Critic)"]

    Review -->|"status == approved"| EndNode(["END (Exit 0)"])
    Review -->|"iteration < max_iterations"| Build
    Review -->|"iteration >= max_iterations"| HITL["hitl_node (LangGraph interrupt)"]

    HITL -->|"retry + guidance"| Build
    HITL -->|"approve / abort"| EndNode
```

## Core Subsystems

### 1. Configuration, CLI & Observability (`src/agent/config.py`, `src/agent/cli.py`)

- **Precedence**: `configure_environment()` loads `.env` via `python-dotenv` with `override=False`, ensuring `CLI flags > existing shell environment > .env file`.
- **LangSmith Tracing**: Supports both modern `LANGSMITH_*` and legacy `LANGCHAIN_*` variables. `build_run_config()` produces a LangGraph `RunnableConfig` containing `configurable.thread_id`, `run_name`, deduplicated `tags`, and structured `metadata` (`run_id`, `build_dir`, `builder_model`, `critic_model`, `skills`, `docs_dirs`, `test_data_dirs`, `test_data_roundtrip`).
- **Model Factory**: `create_chat_model()` routes to `ChatOpenAI` when `--base-url` / `DFDL_BASE_URL` is configured (for local llama.cpp, vLLM, or Ollama servers) and falls back to LangChain's `init_chat_model()` for cloud providers (`google_genai:...`, `openai:...`, `anthropic:...`).

### 2. LangGraph State Machine (`src/agent/state.py`, `src/agent/graph.py`, `src/agent/nodes.py`)

The workflow is compiled as a `StateGraph(DFDLGraphState)` backed by a LangGraph `MemorySaver` checkpointer (supporting `interrupt()` / `Command(resume=...)` pause-and-resume). All diagnostic and guardrail reports stored in `DFDLGraphState` are JSON-serializable dictionaries produced by Pydantic v2 `.model_dump(mode="json")`.

#### `build_node` (Deep Agents Harness)
Constructed via `make_build_node()` and powered by `deepagents.create_deep_agent`. On iteration 1, it snapshots any `--locked-tdml` files via SHA-256 (`snapshot_locked_files`) before the agent runs. The agent receives four sandboxed tool groups plus optional virtual skills:

1. **Scoped `build_dir` File Tools** (`create_build_dir_tools`): `read_build_file`, `write_build_file`, `list_build_files`. Every path passes through `_resolve_within()`, raising `ValueError` on any `..` traversal or symlink escape outside `build/<run_id>/`.
2. **Interactive Daffodil Tools** (`create_daffodil_tools`): `compile_dfdl_schema`, `run_tdml_tests`, and `compile_and_test_dfdl`. Bound to the user-provided `daffodil_bin` and scoped strictly to `build_dir`, allowing the agent to compile, inspect categorized diagnostics, and repair errors iteratively within a single Build turn.
3. **Read-Only Reference Doc Tools** (`create_reference_doc_tools`): `list_reference_docs`, `search_reference_docs`, `read_reference_doc` (registered when `--docs-dir` / `DFDL_DOCS_DIRS` is provided, along with a compact manifest in the prompt).
4. **Dual-Collection RAG Tools** (`create_rag_tools`): `search_dfdl_idioms` (verified Apache Daffodil patterns) and `search_sde_antipatterns` (known Schema Definition Error triggers and fixes).
5. **Virtual Agent Skills** (`load_skill_files`): Resolves `--skill` / `DFDL_SKILLS` inputs (a `SKILL.md` file, single skill directory, or parent skills folder) and mounts text files read-only under `/skills/<skill_name>/...` in Deep Agents' `StateBackend` via `create_file_data()`. Hidden files, `__pycache__`, and binary files are skipped.

#### `test_node` (Deterministic Verification Gate)
A pure-Python node (zero LLM calls) wrapping `DaffodilRunner`:

1. Runs fast-fail compilation (`daffodil save-parser` with `escalateWarningsToErrors=true`) followed by `daffodil test` on the agent's `.tdml` suite.
2. Detects repeat test failures across iterations (`last_failed_cases`) and automatically captures a bounded `-t` trace tail (`trace_tail_lines`) for the first repeated failure.
3. When compilation succeeds, executes all read-only `--locked-tdml` suites.
4. When `--test-data-dir` / `DFDL_TEST_DATA_DIRS` is configured and compilation succeeds, runs `smoke_test_samples()` to parse `.bin`/`.dat`/`.txt` captures under `build/<run_id>/_smoke/` (and byte-compares `daffodil unparse` output when `--roundtrip-test-data` is enabled).

#### `review_node` (Guardrails + Structured Critic)
1. **Deterministic Short-Circuit**: Runs `validate_tdml_guardrails()` first. If any blocker fails, the node rejects immediately without spending an LLM call and returns actionable repair instructions.
2. **SDE RAG Enrichment**: If compile SDEs occurred, queries `kb.search_sde_antipatterns()` and appends relevant anti-pattern docs to the critic prompt.
3. **Structured Critic & Hard Invariant**: Invokes `critic_model.with_structured_output(ReviewDecision)`. A hard Python invariant overrides `approved=True` to `False` if `last_run_report["overall_success"]`, any locked TDML suite, or any raw sample smoke test did not pass.

#### `hitl_node` (Human-in-the-Loop Escalation)
Triggered when `iteration >= max_iterations` without approval. Calls LangGraph `interrupt()` with current status, failed cases, and review feedback. Resuming with `{"action": "retry", "guidance": "...", "extra_iterations": 2}` extends `max_iterations` and routes back to `build_node`; `approve` or `abort` terminates the graph.

### 3. Apache Daffodil Execution Layer (`src/daffodil/runner.py`)

`DaffodilRunner` isolates every CLI call with `cwd=build_dir`, prepends `build_dir` (and optional custom classpath entries) to `DAFFODIL_CLASSPATH`, forwards `DAFFODIL_JAVA_OPTS`, and enforces per-command timeouts. Raw stdout/stderr is parsed into typed Pydantic v2 models (`CompileResult`, `TDMLTestResult`, `ParseResult`, `UnparseResult`, `SampleSmokeResult`, `DaffodilRunReport`) with regex-classified `Diagnostic` entries across seven categories:

- `schema_definition_error` (SDE)
- `schema_definition_warning` (SDW)
- `parse_error`
- `unparse_error` (matched before `parse_error` with word boundaries)
- `validation_error`
- `left_over_data`
- `tdml_error`

### 4. Deterministic TDML Guardrails (`src/daffodil/guardrails.py`)

Prevents reward hacking by validating every agent-authored `.tdml` suite against `GuardrailPolicy`:

- Minimum positive and negative test case counts.
- Strict warning enforcement (`defaultIgnoreUnexpectedWarnings="false"` on `<tdml:testSuite>` or `ignoreUnexpectedWarnings="false"` on every case).
- Non-empty, non-trivial expected error substrings in `<tdml:errors>` / `<tdml:validationErrors>`.
- Round-trip verification (`roundTrip="onePass"` / `"twoPass"`) on positive parser cases.
- Anti-deletion check comparing current `(positive_count, negative_count)` against `previous_case_counts`.
- SHA-256 integrity verification (`verify_locked_files`) ensuring read-only `--locked-tdml` files were not modified or deleted.

### 5. Corpus Mining & Dual-Collection RAG (`src/daffodil/tdml_parser.py`, `src/daffodil/rag.py`)

- **Extraction**: `tdml_parser.py` uses namespace-agnostic `lxml.etree` parsing over `data/raw/daffodil` to extract inline `<tdml:defineSchema>` blocks, external model references, and tagged positive, negative, and SDE test cases.
- **Zero-Overlap Splitting**: Suites are assigned deterministically to `rag_corpus.jsonl` (80%) or `eval_heldout.jsonl` (20%) via SHA-256 hashing of the suite's relative file path, preventing schema leakage between retrieval and evaluation.
- **Separated Retrieval**: `DFDLKnowledgeBase` maintains two isolated collections—`idiom_example` and `sde_antipattern`—so broken SDE schemas never pollute idiom lookups. Retrieval uses zero-dependency BM25 by default and merges with FAISS via Reciprocal Rank Fusion (RRF) when embeddings are provided.

### 6. Read-Only Reference Document Catalog (`src/agent/doc_tools.py`)

`DocCatalog.from_dirs()` ingests reference specifications once at graph construction time under explicit `DocLimits`:

| Limit | Default | Purpose |
| :--- | :--- | :--- |
| `max_file_bytes` | 50 MB | Allows large ICD PDFs while blocking accidental dumps |
| `max_files` | 100 | Caps crawl breadth across all `--docs-dir` paths |
| `max_total_extracted_bytes` | 10 MB | Bounds total in-memory text and chunk indexing |
| `max_read_chars` | 8,000 | Forces bounded paging per `read_reference_doc` call |
| `max_pdf_pages_per_call` | 5 | Keeps dense bit-layout tables legible per read |

PDFs are extracted with `pdfplumber` (preserving field tables as Markdown pipe tables) with per-page `pypdf` fallback; `.docx` uses `python-docx`; `.html`/`.htm` uses `BeautifulSoup` (stripping scripts/styles/nav and converting `<table>` elements to Markdown). Chunks are indexed with an in-memory BM25 scorer.

### 7. Offline & LangSmith Evaluation Harness (`src/evals/dataset_builder.py`, `src/evals/run_evals.py`)

- **Leak-Free Task Construction**: `build_eval_task()` builds `EvalTask` prompts from `eval_heldout.jsonl` while stripping ground-truth schemas and excluding SDE-only negative cases.
- **Oracle Materialization**: `materialize_oracle_tdml()` parses the original held-out `.tdml` file, removes all `<tdml:defineSchema>` blocks and non-oracle cases, and rewrites every remaining test case's `model="..."` attribute to the agent's generated `.dfdl.xsd`.
- **Isolated Scoring**: Each task runs in a freshly reset `build/<eval_run_id>/<task_id>/` directory. Passing build directories are cleaned up by default (`keep_passed_builds=False`), while failing directories are preserved for inspection.
- **Metrics**: `EvalTaskScore` and `daffodil_oracle_evaluator` compute deterministic `positive_parse_rate`, `negative_rejection_rate`, `roundtrip_rate`, `zero_warning_compile`, and `fully_passed` scores, both locally (`eval_report.json`) and as LangSmith experiments (`sync_tasks_to_langsmith_dataset` + `run_langsmith_eval`).

## Security & Isolation Boundaries

| Boundary | Access Mode | Enforcement Mechanism |
| :--- | :--- | :--- |
| `build/<run_id>/` | Read / Write | `_resolve_within()` path-escape guard on file and Daffodil tools |
| `--docs-dir` | Read-Only | Indexed into memory by `DocCatalog`; symlink escapes skipped; no write tools |
| `--skill` | Read-Only | Mounted into Deep Agents' virtual `StateBackend` under `/skills/` |
| `--locked-tdml` | Read-Only | SHA-256 snapshotted on iteration 1 and verified in `review_node` |
| `--test-data-dir` | Read-Only | Consumed by `test_node`; parsed/unparsed outputs written under `build/<run_id>/_smoke/` |
| `data/raw/daffodil` | Read-Only | Git submodule used offline for corpus extraction only |
