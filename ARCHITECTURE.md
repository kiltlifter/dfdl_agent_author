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
    Test --> Review["review_node (Guardrails + Budget HITL + LLM Critic)"]

    Review -->|"status == approved / aborted"| EndNode(["END (Exit 0 / 1)"])
    Review -->|"status == sample_conflict"| ConflictHITL["sample_conflict_hitl_node (LangGraph interrupt)"]
    Review -->|"iteration < max_iterations"| Build
    Review -->|"iteration >= max_iterations"| HITL["hitl_node (LangGraph interrupt)"]

    ConflictHITL -->|"ignore (fast-retest)"| Test
    ConflictHITL -->|"guidance / retry / ignore (needs build)"| Build
    ConflictHITL -->|"abort"| EndNode

    HITL -->|"retry + guidance"| Build
    HITL -->|"approve / abort"| EndNode
```

## Core Subsystems

### 1. Configuration, CLI & Observability (`src/agent/config.py`, `src/agent/cli.py`)

- **Precedence**: `configure_environment()` loads `.env` via `python-dotenv` with `override=False`, ensuring `CLI flags > existing shell environment > .env file`.
- **LangSmith Tracing**: Supports both modern `LANGSMITH_*` and legacy `LANGCHAIN_*` variables. `build_run_config()` produces a LangGraph `RunnableConfig` containing `configurable.thread_id`, `run_name`, deduplicated `tags`, and structured `metadata` (`run_id`, `build_dir`, `builder_model`, `critic_model`, `skills`, `docs_dirs`, `test_data_dirs`, `test_data_roundtrip`).
- **Model Factory & Independent Builder/Critic Routing**: `create_chat_model()` routes to `ChatOpenAI` when `--base-url` / `DFDL_BASE_URL` (or `--critic-base-url` / `DFDL_CRITIC_BASE_URL`) is configured for OpenAI-compatible local servers (`llama.cpp`, `vLLM`, `Ollama`), while models using an explicit LangChain provider prefix (`google_genai:...`, `openai:...`, `anthropic:...`, etc.) automatically bypass `DFDL_BASE_URL` and route through `init_chat_model()`. This preserves Ollama-style `model:tag` names (e.g. `qwen2.5-coder:32b`) while enabling mixed setups such as a local builder paired with a cloud Gemini critic. Missing provider integration packages fail early with an explicit `uv add <package>` hint.

### 2. LangGraph State Machine (`src/agent/state.py`, `src/agent/graph.py`, `src/agent/nodes.py`)

The workflow is compiled as a `StateGraph(DFDLGraphState)` backed by a LangGraph `MemorySaver` checkpointer (supporting `interrupt()` / `Command(resume=...)` pause-and-resume). All diagnostic and guardrail reports stored in `DFDLGraphState` are JSON-serializable dictionaries produced by Pydantic v2 `.model_dump(mode="json")`.

#### `build_node` (Deep Agents Harness)
Constructed via `make_build_node()` and powered by `deepagents.create_deep_agent` with `FilesystemMiddleware(tools=["ls", "read_file"])` (restricting both the main agent and its `task` subagent to read-only virtual `/skills/` and offloaded tool outputs while removing redundant virtual `write_file`, `edit_file`, `glob`, `grep`, and `execute` tools). Any provider `ModelRefusalError` is caught and recorded into `error_history` rather than crashing the pipeline. On iteration 1, it snapshots any `--locked-tdml` files via SHA-256 (`snapshot_locked_files`), scans `build_dir` for pre-existing text files (injecting a resume manifest so the agent extends partial workspaces with `patch_build_file` instead of overwriting from scratch), and seeds `previous_case_counts` from any pre-existing `agent_tests.tdml` to enforce cross-run anti-deletion. The agent receives four sandboxed tool groups plus optional virtual skills:

1. **Scoped `build_dir` File Tools** (`create_build_dir_tools`): `read_build_file` (with optional line-range slicing), `write_build_file`, `patch_build_file` (targeted exact search-and-replace), `list_build_files`. Every path passes through `_resolve_within()`, raising `ValueError` on any `..` traversal or symlink escape outside `build/<run_id>/`.
2. **Interactive Daffodil Tools** (`create_daffodil_tools`): `compile_dfdl_schema`, `run_tdml_tests`, and `compile_and_test_dfdl`. Bound to the user-provided `daffodil_bin` and scoped strictly to `build_dir`, allowing the agent to compile, inspect categorized diagnostics, and repair errors iteratively within a single Build turn.
3. **Read-Only Reference Doc Tools** (`create_reference_doc_tools`): `list_reference_docs`, `search_reference_docs`, `read_reference_doc` (registered when `--docs-dir` / `DFDL_DOCS_DIRS` is provided, along with a compact manifest in the prompt).
4. **Dual-Collection RAG Tools** (`create_rag_tools`): `search_dfdl_idioms` (verified Apache Daffodil patterns) and `search_sde_antipatterns` (known Schema Definition Error triggers and fixes).
5. **Virtual Agent Skills** (`load_skill_files`): Resolves `--skill` / `DFDL_SKILLS` inputs (a `SKILL.md` file, single skill directory, or parent skills folder) and mounts text files read-only under `/skills/<skill_name>/...` in Deep Agents' `StateBackend` via `create_file_data()`. Hidden files, `__pycache__`, and binary files are skipped.

#### `test_node` (Deterministic Verification Gate)
A pure-Python node (zero LLM calls) wrapping `DaffodilRunner`:

1. Runs fast-fail compilation (`daffodil save-parser` with `escalateWarningsToErrors=true`) followed by `daffodil test` on the agent's `.tdml` suite.
2. Detects repeat test failures across iterations (`last_failed_cases`) and automatically captures a bounded `-t` trace tail (`trace_tail_lines`) for the first repeated failure.
3. When compilation succeeds, executes all read-only `--locked-tdml` suites.
4. When `--test-data-dir` / `DFDL_TEST_DATA_DIRS` is configured and compilation succeeds, runs `smoke_test_samples()` to parse `.bin`/`.dat`/`.txt` captures under `build/<run_id>/_smoke/` (skipping any `ignored_sample_paths` quarantined via HITL and byte-comparing `daffodil unparse` output when `--roundtrip-test-data` is enabled). For any failing or round-trip-mismatched sample, `DaffodilRunner` records `size_bytes`, `failure_byte_offset`, and a bounded hex+ASCII `hex_preview` (header bytes plus a context window around the failure offset).

#### `review_node` (Guardrails + Artifact Collector + Structured Critic)
1. **Deterministic Short-Circuit**: Runs `validate_tdml_guardrails()` first. If any blocker fails, the node rejects immediately without spending an LLM call and returns actionable repair instructions.
2. **Multi-File Artifact Collection & Optional Budget HITL**: `_collect_review_artifacts()` gathers all `.dfdl.xsd` files in `build_dir` (primary schema first, excluding `_smoke/`) plus the agent's `.tdml` suite under `review_max_schema_chars` (default `30,000`) and `review_max_tdml_chars` (default `15,000`). If truncated and interactive budget HITL is enabled, `review_node` pauses via `interrupt(kind="budget_exceeded")` *before* invoking the critic LLM.
3. **Compact Diagnostics & SDE RAG Enrichment**: `_format_review_reports()` condenses compile, TDML, locked-suite, and raw sample smoke results (including `SampleSmokeResult.error`, diagnostics, and `hex_preview`, omitting noisy raw stdout/stderr blobs). If compile SDEs occurred, `kb.search_sde_antipatterns()` appends relevant anti-patterns; if `--docs-dir` is active, the shared `DocCatalog` manifest summary is included.
4. **Structured Critic, Hard Invariant & Conflict Routing**: Invokes `critic_model.with_structured_output(ReviewDecision)` against a 4-point DFDL rubric (`approved`, `root_cause`, `spec_gaps`, `repair_instructions`, plus `suspected_sample_mismatch`, `sample_mismatch_reason`, and `mismatched_sample_paths`). A hard Python invariant overrides `approved=True` to `False` if `last_run_report["overall_success"]`, any locked TDML suite, or any active raw sample smoke test did not pass. If the critic flags an undismissed spec-vs-sample conflict, `review_node` sets `status="sample_conflict"` so the graph routes to `sample_conflict_hitl_node`.

#### Human-in-the-Loop (HITL) Checkpoints & Selection Implications

The graph provides **three** `interrupt()` checkpoints backed by LangGraph's `MemorySaver` checkpointer. Interrupt placement is deliberate to remain safe under LangGraph's node-replay resume semantics:

- `budget_exceeded` executes inside `review_node` **before** `structured_critic.invoke()`, so resuming only replays cheap deterministic file reads and never duplicates an LLM call.
- `spec_sample_conflict` executes in its own dedicated **`sample_conflict_hitl_node`** *after* `review_node` finishes, ensuring resuming never re-invokes the critic LLM.
- `hitl_node` executes as a dedicated node when `iteration >= max_iterations`.

Headless evaluation harnesses (`run_eval_suite` and `run_langsmith_eval`) set `allow_budget_hitl=False` and `allow_sample_conflict_hitl=False` so automated benchmarks never pause.

##### 1. Review Artifact Budget Checkpoint (`kind="budget_exceeded"` in `review_node`)
- **When it triggers**: After TDML guardrails pass, if total `.dfdl.xsd` chars exceed `review_max_schema_chars` (`30,000`) or `.tdml` chars exceed `review_max_tdml_chars` (`15,000`), `allow_budget_hitl=True`, and the current artifact sizes exceed any previously acknowledged `review_truncation_approved_sizes`.
- **Prompted selections & implications**:

| Selection | Resume Action | State & Routing Effect | Practical Implications |
| :--- | :--- | :--- | :--- |
| `[e]xpand` | `{"action": "expand", ...}` | Raises `review_max_schema_chars` / `review_max_tdml_chars` in state to fit the full files, re-collects untruncated artifacts, and continues straight into the critic LLM call. | Higher critic input-token cost for the rest of the run, but guarantees the critic audits every companion `.dfdl.xsd` and `.tdml` line without blind spots. |
| `[c]ontinue` | `{"action": "continue"}` | Records `review_truncation_approved_sizes = (actual_schema_chars, actual_tdml_chars)` and sends truncated excerpts (marked with explicit truncation banners) to the critic. | Caps token usage and avoids re-prompting on later iterations unless files grow even larger; however, the critic may miss `spec_gaps` in omitted tail sections. |
| `[q]uit` | `{"action": "abort"}` | Sets `status="aborted"`; `route_after_review` terminates at `END` (CLI exits `1`). | Stops immediately before spending a critic call so you can inspect or prune stray `.dfdl.xsd` files in `build_dir`. |
| `--non-interactive` | Auto-`continue` | Logs a `[warn]` to `stderr` with actual vs. budget sizes and continues truncated. | Prevents CI/Docker runs from hanging while making truncation visible in logs. |

##### 2. Spec-vs-Sample Data Conflict Checkpoint (`kind="spec_sample_conflict"` in `sample_conflict_hitl_node`)
- **When it triggers**: When `review_node` rejects a run, at least one raw sample smoke test failed, the critic sets `suspected_sample_mismatch=True` with concrete byte-level evidence (citing `hex_preview`, offsets, or diagnostics vs. the ICD), `allow_sample_conflict_hitl=True`, and at least one flagged sample path is not yet in `sample_conflict_dismissed_paths`.
- **Prompted selections & implications**:

| Selection | Resume Action | State & Routing Effect | Practical Implications |
| :--- | :--- | :--- | :--- |
| `[i]gnore` | `{"action": "ignore", "paths": [...]}` | Appends flagged sample path(s) to `ignored_sample_paths` (skipped by `smoke_test_samples()` for the rest of this run). If `last_run_report.overall_success` and all locked suites passed with no `spec_gaps`, sets `status="retest"` and routes directly to **`test_node`**; otherwise routes to **`build_node`**. | Declares the **ICD authoritative** over the mismatched capture(s). The fast-retest path avoids wasting a builder turn and re-verifies immediately; note that the quarantined file(s) are no longer validated for the remainder of the run (files on disk are untouched). |
| `[g]uidance` | `{"action": "guidance", "guidance": "..."}` | Adds flagged paths to `sample_conflict_dismissed_paths`, stores operator instructions in `human_guidance`, sets `status="running"`, and routes to **`build_node`**. | Declares the **sample data authoritative** (or clarifies framing/ICD version differences, e.g., *"strip 4-byte transport prefix"*). Suppresses repeat conflict prompts for the same files while the builder adapts the schema and TDML suite. |
| `[r]etry` | `{"action": "retry", "guidance": "..."}` | Adds flagged paths to `sample_conflict_dismissed_paths`, attaches optional `human_guidance`, sets `status="running"`, and routes to **`build_node`**. | Treats the failure as an **ordinary schema bug** rather than bad sample data. Prevents the conflict prompt from re-triggering on those same files while the builder debugs. |
| `[q]uit` | `{"action": "abort"}` | Sets `status="aborted"`; `route_after_sample_conflict` terminates at `END` (CLI exits `1`). | Halts early without burning remaining iterations so you can fix or replace the sample captures in `--test-data-dir`. |
| `--non-interactive` | Auto-`retry` | Logs a `[warn]` to `stderr` with the flagged paths and critic diagnosis, then resumes with `retry`. | Keeps CI/headless pipelines moving without hanging or silently dropping sample tests. |

##### 3. Max-Iterations Exhaustion Checkpoint (`hitl_node`)
- **When it triggers**: When `review_node` does not approve and `iteration >= max_iterations` (without routing to `sample_conflict_hitl_node`).
- **Prompted selections & implications**:

| Selection | Resume Action | State & Routing Effect | Practical Implications |
| :--- | :--- | :--- | :--- |
| `[r]etry` | `{"action": "retry", "guidance": "...", "extra_iterations": 2}` | Extends `max_iterations` by 2, injects `human_guidance` into the next prompt, sets `status="running"`, and routes back to **`build_node`**. | Continues iterating in the same `build_dir` with preserved `previous_case_counts`, `locked_snapshots`, expanded budgets, and ignored/dismissed sample state. |
| `[a]pprove` | `{"action": "approve"}` | Sets `status="approved"` and terminates at `END` (CLI exits `0`). | **Operator override**: accepts the current artifacts in `build_dir` *as-is*, bypassing unresolved critic rejections, `spec_gaps`, or failing smoke/TDML checks. Use only when you have manually inspected the generated schema. |
| `[q]uit` | `{"action": "abort"}` | Sets `status="aborted"` and terminates at `END` (CLI exits `1`). | Stops the run while preserving all artifacts in `build/<run_id>/` for manual inspection or later resumption via `--build-dir`. |
| `--non-interactive` | Auto-`abort` | Automatically resumes with `abort` (CLI exits `1`). | Guarantees failing CI/headless runs fail loudly rather than blocking for terminal input. |

### 3. Apache Daffodil Execution Layer (`src/daffodil/runner.py`)

`DaffodilRunner` isolates every CLI call with `cwd=build_dir`, prepends `build_dir` (and optional custom classpath entries) to `DAFFODIL_CLASSPATH`, forwards `DAFFODIL_JAVA_OPTS`, and enforces per-command timeouts. Raw stdout/stderr is parsed into typed Pydantic v2 models (`CompileResult`, `TDMLTestResult`, `ParseResult`, `UnparseResult`, `SampleSmokeResult`—including `size_bytes`, `failure_byte_offset`, and bounded hex+ASCII `hex_preview` on failing captures plus `ignored_paths` filtering—and `DaffodilRunReport`) with regex-classified `Diagnostic` entries across seven categories:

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
| `max_files` | 300 | Caps crawl breadth across all `--docs-dir` paths |
| `max_total_extracted_bytes` | 10 MB | Bounds total in-memory text and chunk indexing |
| `max_read_chars` | 8,000 | Forces bounded paging per `read_reference_doc` call |
| `max_pdf_pages_per_call` | 5 | Keeps dense bit-layout tables legible per read |

PDFs are extracted with `pdfplumber` (preserving field tables as Markdown pipe tables) with per-page `pypdf` fallback; `.docx` uses `python-docx`; `.html`/`.htm` uses `BeautifulSoup` (stripping scripts/styles/nav and converting `<table>` elements to Markdown); plain text formats (`.md`, `.txt`, `.csv`, `.json`, `.xml`, `.xsd`) are ingested directly. Chunks are indexed with an in-memory BM25 scorer.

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
