# dfdl_agent_author

`dfdl_agent_author` is a LangChain, LangGraph, and Deep Agents pipeline for authoring, iteratively testing, and reviewing Apache Daffodil DFDL schemas (`.dfdl.xsd`) with positive and negative TDML test suites (`.tdml`).

## Features

- **Iterative Build-Test-Review Loop**: A Deep Agents builder authors and incrementally patches (`.dfdl.xsd`, `.tdml`) inside an isolated `build/<run_id>/` directory—automatically resuming pre-existing workspaces—compiles and tests interactively with Apache Daffodil, and hands off to a deterministic `test_node` and guardrail-enforced `review_node`.
- **Anti-Reward-Hacking Guardrails & HITL Checkpoints**: Enforces positive and negative TDML coverage, `ignoreUnexpectedWarnings="false"`, non-trivial expected error assertions, round-trip parsing/unparsing, cross-run anti-deletion, SHA-256 tamper checks on `--locked-tdml` suites, and three interactive HITL checkpoints (review artifact budget expansion, early spec-vs-sample conflict resolution, and max-iterations escalation).
- **Dual-Collection DFDL RAG**: Mines Apache Daffodil's own `.tdml` corpus into separate **DFDL idiom examples** and **Schema Definition Error (SDE) anti-patterns** indexed with zero-dependency BM25 (plus optional FAISS hybrid RRF).
- **Read-Only Reference Spec Reader**: Indexes `--docs-dir` folders (up to 300 files) containing PDFs (with `pdfplumber` table extraction + `pypdf` fallback), DOCX, HTML, Markdown, CSV, JSON, XML, and XSD files under strict size/read limits.
- **Raw Capture Smoke Testing & Hex Diagnostics**: Parses (and optionally byte-compares round-trip unparsing for) raw `.bin`, `.dat`, and `.txt` files via `--test-data-dir` and `--roundtrip-test-data`, attaching bounded hex+ASCII header and failure-offset previews on failures.
- **Mixed-Provider Routing, Skills & LangSmith Integration**: Supports local OpenAI-compatible models, cloud providers, or mixed setups (e.g., local builder + Gemini critic), imports local `SKILL.md` skills via `--skill`, and traces runs to LangSmith.

## Repository Layout

```text
dfdl_agent_author/
├── src/
│   ├── daffodil/
│   │   ├── runner.py            # Apache Daffodil CLI wrapper (save-parser, test, parse, unparse)
│   │   ├── tdml_parser.py       # TDML corpus extractor & deterministic 80/20 splitter
│   │   ├── rag.py               # Dual-collection BM25/FAISS DFDL knowledge base & RAG tools
│   │   └── guardrails.py        # TDML coverage, warning, anti-deletion & SHA-256 checks
│   ├── agent/
│   │   ├── checkpointer.py      # Stdlib SQLite LangGraph checkpointer for durable --resume
│   │   ├── config.py            # .env loader, AppSettings, LangSmith RunnableConfig builder
│   │   ├── state.py             # LangGraph DFDLGraphState & ReviewDecision models
│   │   ├── doc_tools.py         # Read-only reference doc catalog & LangChain tools
│   │   ├── nodes.py             # build_node, test_node, review_node, HITL nodes, tool factories
│   │   ├── graph.py             # Compiled LangGraph state machine & routing
│   │   └── cli.py               # Main CLI entrypoint (uv run python -m agent.cli)
├── scripts/
│   └── setup_mavlink_example.py # Stdlib helper to populate example/specs and example/samples
├── example/
│   ├── prompt/
│   │   └── MAVLINK_DFDL.md      # End-to-end MAVLink v1 prompt template (tracked)
│   ├── specs/                   # Downloaded upstream specifications (gitignored)
│   ├── samples/                 # Populated binary .bin test captures (gitignored)
│   └── build/                   # Example run outputs (gitignored)
├── tests/
│   ├── daffodil/                # test_runner.py, test_tdml_parser.py, test_rag.py, test_guardrails.py
│   ├── agent/                   # test_agent.py, test_doc_tools.py
│   └── test_setup_mavlink_example.py
├── data/
│   ├── raw/daffodil/            # Read-only Apache Daffodil git submodule
│   ├── processed/               # rag_corpus.jsonl
│   └── index/                   # Persisted DFDLKnowledgeBase index
├── build/                       # Ephemeral per-run schemas, parsers, traces (gitignored)
├── docker/
│   └── Dockerfile               # Container image with Python 3.14, uv, JRE, and Apache Daffodil
├── .dockerignore                # Excludes secrets, .venv, build/, and raw submodule from Docker context
├── ARCHITECTURE.md              # System architecture and subsystem design
├── pyproject.toml               # Project metadata and direct Python dependencies
├── uv.lock                      # Locked, reproducible dependency resolution for uv
├── .python-version              # Pinned Python version (3.14)
└── env_example.txt              # Environment template (copy to .env)
```

## Prerequisites & Environment Setup

### 1. Clone the Repository (with Submodule)

The Apache Daffodil repository is configured as a read-only git submodule under `data/raw/daffodil` for building the RAG corpus:

```bash
git clone --recurse-submodules https://github.com/kiltlifter/dfdl_agent_author.git
cd dfdl_agent_author
```

If you already cloned without `--recurse-submodules`, initialize it with:

```bash
git submodule update --init --recursive
```

### 2. Install Java & Apache Daffodil CLI

Apache Daffodil runs on the JVM (Java 17+ recommended for Daffodil 4.x; 3.9.0+ supported). Download a binary release from [Apache Daffodil Releases](https://daffodil.apache.org/releases/), extract it, and add its `bin/` directory to your `PATH` (or set `DAFFODIL_BIN` in `.env`):

```bash
# Example: install Apache Daffodil 4.3.1 into /opt/daffodil
curl -fsSL https://archive.apache.org/dist/daffodil/4.3.1/bin/apache-daffodil-4.3.1-bin.tgz \
  | tar -xz -C /opt
export PATH="/opt/apache-daffodil-4.3.1-bin/bin:$PATH"

daffodil --version
```

### 3. Pull Python Dependencies with `uv`

This project manages its Python runtime (pinned to Python 3.14 via `.python-version`), virtual environment (`.venv/`), and dependencies with [`uv`](https://docs.astral.sh/uv/) using `pyproject.toml` and `uv.lock`.

Install `uv` if you do not already have it:

```bash
# Linux / macOS
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Sync the project environment from the lockfile:

```bash
uv sync
```

What `uv sync` does automatically:
- Downloads and configures Python `3.14` (if not already present on your system) per `.python-version` and `requires-python = ">=3.14"`.
- Creates `.venv/` and installs the exact pinned versions recorded in `uv.lock` — including `langchain`, `langchain-core`, `langchain-openai`, `deepagents`, `pydantic`, `lxml`, `dotenv`, `pdfplumber`, `pypdf`, `python-docx`, `beautifulsoup4`, and `pytest`.
- Installs the workspace in editable mode so `uv run` can import `agent` and `daffodil` directly without extra path setup.

Use `uv sync --locked` in CI or production environments to guarantee `uv.lock` is never modified during installation.

#### Optional Model Providers & Extras

`langchain-openai` (used for both OpenAI and local OpenAI-compatible servers such as llama.cpp, vLLM, and Ollama) is included by default. If you use other cloud LLM providers or FAISS vector retrieval, add them with `uv add` (which updates `pyproject.toml` and `uv.lock`) or pass them transiently via `uv run --with`:

```bash
# Google Gemini (google_genai:...)
uv add langchain-google-genai

# Anthropic Claude (anthropic:...)
uv add langchain-anthropic

# Optional FAISS hybrid vector search
uv add faiss-cpu
```

> **Tip:** Prefix commands with `uv run` (for example `uv run python -m agent.cli ...` or `uv run pytest tests/`) to execute inside `.venv` automatically, or activate the environment manually with `source .venv/bin/activate`.

### 4. Configure `.env`

Copy the template file and edit it for your environment:

```bash
cp env_example.txt .env
```

Configuration precedence is: **CLI flags > existing shell environment > `.env` file** (`.env` is gitignored so credentials are never committed).

#### Model Provider Settings

- **Local OpenAI-compatible server** (`llama.cpp`, `vLLM`, `Ollama`):
  ```dotenv
  DFDL_BUILDER_MODEL=qwen2.5-coder-32b
  DFDL_CRITIC_MODEL=qwen2.5-coder-32b
  DFDL_BASE_URL=http://localhost:8080/v1
  OPENAI_API_KEY=local-not-needed
  ```
- **Mixed setup (local builder + cloud judge, or separate endpoints)**: models with an explicit LangChain provider prefix (`google_genai:...`, `anthropic:...`, `openai:...`, etc.) automatically route through their cloud provider instead of inheriting `DFDL_BASE_URL` (while Ollama-style tags such as `qwen2.5-coder:32b` continue using `DFDL_BASE_URL`). You can also point the critic at a second local OpenAI-compatible server via `DFDL_CRITIC_BASE_URL`:
  ```dotenv
  # Local builder + Gemini critic (requires `uv add langchain-google-genai`)
  DFDL_BUILDER_MODEL=qwen2.5-coder-32b
  DFDL_BASE_URL=http://localhost:8080/v1
  OPENAI_API_KEY=local-not-needed
  DFDL_CRITIC_MODEL=google_genai:gemini-2.5-pro
  GOOGLE_API_KEY=your_key_here
  ```
- **Cloud provider** (Google Gemini, OpenAI, Anthropic): comment out `DFDL_BASE_URL` and `OPENAI_BASE_URL`, then use LangChain's `provider:model` format with an underscore:
  ```dotenv
  # Google Gemini (requires `uv add langchain-google-genai`)
  DFDL_BUILDER_MODEL=google_genai:gemini-2.5-flash
  DFDL_CRITIC_MODEL=google_genai:gemini-2.5-flash
  GOOGLE_API_KEY=your_key_here

  # Or OpenAI
  # DFDL_BUILDER_MODEL=openai:gpt-4o
  # DFDL_CRITIC_MODEL=openai:gpt-4o-mini
  # OPENAI_API_KEY=sk-...

  # Or Anthropic (requires `uv add langchain-anthropic`)
  # DFDL_BUILDER_MODEL=anthropic:claude-sonnet-4-20250514
  # ANTHROPIC_API_KEY=sk-ant-...
  ```

#### Daffodil, LangSmith & Default Input Settings

- **Apache Daffodil & JVM**: set `DAFFODIL_BIN` (defaults to `daffodil` on `PATH`), optional `DAFFODIL_CLASSPATH`, and `DAFFODIL_JAVA_OPTS` (for example `-Xmx4g` for large schemas).
- **LangSmith Tracing** (optional): set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY=...`, and `LANGSMITH_PROJECT=dfdl-agent-author` (or pass `--no-tracing` to disable per run).
- **Default Paths** (optional, merged with CLI flags): `DFDL_SKILLS`, `DFDL_DOCS_DIRS`, `DFDL_TEST_DATA_DIRS`, and `DFDL_TEST_DATA_ROUNDTRIP=true`.

### 5. Verify Your Setup

```bash
daffodil --version
uv run pytest tests/
```

## Building the DFDL RAG Corpus

Once `data/raw/daffodil` is populated via git submodules, extract Apache Daffodil's TDML corpus into `data/processed/rag_corpus.jsonl` and build the BM25 index:

```bash
uv run python -m daffodil.tdml_parser \
  --daffodil-dir data/raw/daffodil \
  --out-dir data/processed \
  --eval-ratio 0.0

uv run python -m daffodil.rag build \
  --corpus data/processed/rag_corpus.jsonl \
  --index-dir data/index
```

You can also smoke-test queries directly against the saved index:

```bash
uv run python -m daffodil.rag query "choiceDispatchKey binary" --collection idiom_example -k 3
```

If you skip indexing, `agent.cli` falls back to loading `data/processed/rag_corpus.jsonl` in memory (or runs with an empty knowledge base if neither exists).

## Running the Agent CLI

### Minimal Inline Spec

```bash
uv run python -m agent.cli \
  --spec "4-byte big-endian unsigned int length followed by UTF-8 payload" \
  --root-element Packet
```

### Full Spec with Reference Docs, Skills, Locked TDML, and Raw Sample Data

```bash
uv run python -m agent.cli \
  --spec-file specs/header.md \
  --root-element Header \
  --docs-dir ./specs/icd_pdfs \
  --skill ./skills/ \
  --locked-tdml ./tests/fixtures/header_golden.tdml \
  --test-data-dir ./samples/valid_captures \
  --roundtrip-test-data \
  --max-iterations 5
```

### CLI Flag Reference

| Flag | `.env` Equivalent | Description |
| :--- | :--- | :--- |
| `--spec` / `--spec-file` | — | Inline specification text or path to a spec file (your prompt to the agent) (required unless `--resume` is used) |
| `--resume` / `--thread-id` | — | Resume a paused/interrupted run from `<build_dir>/.checkpoints.sqlite` (optional explicit `thread_id`) |
| `--root-element` | — | DFDL root element name |
| `--docs-dir` (repeatable) | `DFDL_DOCS_DIRS` | Read-only folders of PDF/DOCX/HTML/MD/TXT/CSV/JSON/XML/XSD reference specs |
| `--skill` (repeatable) | `DFDL_SKILLS` | `SKILL.md` file, single skill folder, or parent skills directory |
| `--locked-tdml` (repeatable) | — | Read-only ground-truth `.tdml` suites enforced and SHA-256 verified |
| `--test-data-dir` (repeatable) | `DFDL_TEST_DATA_DIRS` | Folders of raw `.bin`/`.dat`/`.txt` captures to smoke-test via `daffodil parse` |
| `--roundtrip-test-data` | `DFDL_TEST_DATA_ROUNDTRIP` | Also run `daffodil unparse` and byte-compare raw sample outputs |
| `--sample` (repeatable) | — | Inline sample input strings passed as authoring hints |
| `--build-dir` | — | Output directory (default: `build/run_<UTC_timestamp>`; resumes if already populated) |
| `--max-iterations` | — | Maximum Build → Test → Review iterations before `hitl_node` pause (default: `5`) |
| `--max-build-calls` | `DFDL_MAX_BUILD_CALLS` | Max inner LLM calls per Build turn via `ModelCallLimitMiddleware` (default: `30`) |
| `--daffodil-bin` | `DAFFODIL_BIN` | Path to the Apache Daffodil CLI binary |
| `--index-dir` / `--corpus` | — | Persisted RAG index dir (default: `data/index`) and fallback JSONL corpus |
| `--builder-model` / `--critic-model` | `DFDL_BUILDER_MODEL` / `DFDL_CRITIC_MODEL` | LLM identifiers for the Build DeepAgent and Review Critic |
| `--base-url` / `--api-key` | `DFDL_BASE_URL` / `OPENAI_API_KEY` | OpenAI-compatible endpoint and API key (local builder/default) |
| `--critic-base-url` / `--critic-api-key` | `DFDL_CRITIC_BASE_URL` / — | Optional separate endpoint and API key for the Review Critic |
| `--temperature` | — | Sampling temperature for the Build DeepAgent (default: `0.0`) |
| `--langsmith-project` / `--no-tracing` | `LANGSMITH_PROJECT` / `LANGSMITH_TRACING` | Override LangSmith project or disable tracing for a run |
| `--non-interactive` | — | Never block on HITL prompts (continues truncated on budget prompt, warns & retries on sample conflict, aborts on max-iterations pause) |
| `--env-file` | — | Path to `.env` file (default: `.env`) |

### Human-in-the-Loop (HITL), Durable Checkpoints & Outputs

Every CLI run persists its LangGraph state to `<build_dir>/.checkpoints.sqlite` using a zero-dependency SQLite checkpointer (`SqliteCheckpointSaver`). If the process or container exits while paused at any HITL prompt (or crashes mid-run), resume the exact checkpointed thread without losing iteration count, failure history, expanded budgets, or ignored sample lists:

```bash
uv run python -m agent.cli --resume build/<run_id>
```

Three interactive HITL checkpoints protect runs:

- **Review budget check (`review_node`)**: If the generated `.dfdl.xsd` files or `.tdml` suite exceed the default critic review character budgets (`120,000` / `180,000` chars), the CLI pauses and lets you `[e]xpand` the budget to review the full files, `[c]ontinue` with truncated excerpts, or `[q]uit` (under `--non-interactive`, it automatically continues truncated and logs a warning to `stderr`).
- **Spec-vs-sample conflict check (`sample_conflict_hitl`)**: When raw `--test-data-dir` smoke tests fail, Daffodil attaches a bounded hex+ASCII header (and failure-offset) preview to the failure report. If the critic detects structural evidence that a capture itself contradicts the provided spec/ICD (e.g., extra framing bytes, wrong protocol version, truncation), the CLI pauses early and displays the hex preview so you can `[i]gnore` the mismatched sample(s) for this run, provide `[g]uidance` to adapt the schema, `[r]etry` as a schema bug, or `[q]uit` (under `--non-interactive`, it logs a warning and continues iterating).
- **Max-iterations pause (`hitl_node`)**: If the schema is not approved within `--max-iterations`, the graph pauses and prompts you to `[r]etry` with guidance (adding 2 iterations), `[a]pprove with override` (recording `"status": "approved_with_override"`, `"human_override": true`, and an optional override reason so manual overrides never masquerade as clean passes), or `[q]uit` (or aborts automatically with `--non-interactive`).

On completion, the CLI prints a JSON summary to stdout (`status`, `thread_id`, `iteration`, `build_dir`, `schema_path`, `tdml_path`, `automated_checks_passed`, `human_override`, `override_reason`, `ignored_sample_paths`, `skills_loaded`, `docs_dirs`, `test_data_dirs`, `sample_smoke_total`, `sample_smoke_passed`, `last_failed_cases`, `review_feedback`, `langsmith_project`) and exits:
- **`0`** on clean automated + critic `approved`
- **`2`** on manual `approved_with_override`
- **`1`** on `aborted` / failure

You can run Daffodil directly against the generated schema:

```bash
daffodil parse -s build/<run_id>/schema.dfdl.xsd -r Header ./samples/capture_01.bin -o out.xml
daffodil unparse -s build/<run_id>/schema.dfdl.xsd -r Header out.xml -o roundtrip.bin
diff -s ./samples/capture_01.bin roundtrip.bin
```

## Deploying with Docker

A ready-to-build image definition lives at `docker/Dockerfile` (paired with `.dockerignore` in the repository root). It bundles Python 3.14, all `uv`-locked dependencies from `pyproject.toml` / `uv.lock`, a headless Java runtime, and the Apache Daffodil CLI into a single reproducible container.

> **Optional providers:** If you use Google Gemini, Anthropic Claude, or FAISS (`langchain-google-genai`, `langchain-anthropic`, `faiss-cpu`), run `uv add <package>` before building so the package is captured in `pyproject.toml` and `uv.lock`.

### 1. Build the Image

Run `docker build` from the repository root so `docker/Dockerfile` can read `pyproject.toml`, `uv.lock`, `.python-version`, and `src/`:

```bash
docker build -f docker/Dockerfile -t dfdl-agent-author:latest .

# Optionally pin a different Apache Daffodil release
docker build -f docker/Dockerfile \
  --build-arg DAFFODIL_VERSION=4.2.0 \
  -t dfdl-agent-author:latest .
```

To bake a pre-built RAG index directly into the image instead of mounting it at runtime, uncomment `COPY data/index ./data/index` in `docker/Dockerfile`.

### 2. Run the Container

Pass credentials at runtime via `--env-file .env` (never bake `.env` into the image), mount `build/` read-write to collect generated schemas/TDML suites, and mount reference docs, skills, raw samples, or a pre-built RAG index as read-only (`:ro`). If your local `.env` sets a host-specific `DAFFODIL_BIN` path, override it with `-e DAFFODIL_BIN=/opt/daffodil/bin/daffodil` (or `--daffodil-bin daffodil`). On SELinux-enforcing Linux hosts (Fedora/RHEL/Rocky), append `:z` (or `:ro,z`) to each `-v` mount so the container can access mounted host directories.

```bash
# Interactive run (supports terminal HITL prompts with -it)
docker run --rm -it \
  --env-file .env \
  -v "$(pwd)/build:/app/build" \
  -v "$(pwd)/specs:/app/specs:ro" \
  -v "$(pwd)/samples:/app/samples:ro" \
  -v "$(pwd)/data/index:/app/data/index:ro" \
  dfdl-agent-author:latest \
  --spec-file /app/specs/header.md \
  --root-element Header \
  --docs-dir /app/specs/icd_pdfs \
  --test-data-dir /app/samples/valid_captures \
  --roundtrip-test-data \
  --max-iterations 5
```

#### Headless / CI Execution

For non-interactive jobs or CI pipelines, drop `-it` and pass `--non-interactive` so the container exits cleanly instead of waiting for terminal input if HITL is triggered:

```bash
docker run --rm \
  --env-file .env \
  -v "$(pwd)/build:/app/build" \
  -v "$(pwd)/data/index:/app/data/index:ro" \
  dfdl-agent-author:latest \
  --spec "4-byte big-endian unsigned int length followed by UTF-8 payload" \
  --root-element Packet \
  --non-interactive
```

#### Connecting to a Local LLM Server on the Host

If your LLM server (`llama.cpp`, `vLLM`, or `Ollama`) runs on the Docker host at `localhost:8080`, `localhost` inside the container refers to the container itself. Map `host.docker.internal` and override `DFDL_BASE_URL` at runtime:

```bash
docker run --rm -it \
  --add-host=host.docker.internal:host-gateway \
  --env-file .env \
  -e DFDL_BASE_URL=http://host.docker.internal:8080/v1 \
  -v "$(pwd)/build:/app/build" \
  -v "$(pwd)/data/index:/app/data/index:ro" \
  dfdl-agent-author:latest \
  --spec "4-byte big-endian unsigned int length followed by UTF-8 payload" \
  --root-element Packet
```

### 3. End-to-End Example: MAVLink v1 (`example/`)

To avoid checking large upstream specifications or binary `.bin` captures into git, `example/specs/`, `example/samples/`, and `example/build/` are gitignored while `example/prompt/MAVLINK_DFDL.md` and `scripts/setup_mavlink_example.py` are tracked.

After building the Docker image, populate `example/specs/` (official `serialization.html`, `minimal.xml`, `common.xml`) and `example/samples/` (CRC-16-verified raw MAVLink v1 `.bin` frames extracted from a public `.tlog`, with local CRC-verified fallback synthesis if offline):

```bash
# 1. Populate example/specs and example/samples (stdlib-only Python, no extra deps)
python3 scripts/setup_mavlink_example.py --clean

# 2. Run the containerized agent against the MAVLink v1 example
docker run --rm -it \
  --env-file .env \
  -e DAFFODIL_BIN=/opt/daffodil/bin/daffodil \
  -v "$(pwd)/example/build:/app/build:z" \
  -v "$(pwd)/example/prompt:/app/example/prompt:ro,z" \
  -v "$(pwd)/example/specs:/app/example/specs:ro,z" \
  -v "$(pwd)/example/samples:/app/example/samples:ro,z" \
  -v "$(pwd)/data/index:/app/data/index:ro,z" \
  dfdl-agent-author:latest \
  --spec-file /app/example/prompt/MAVLINK_DFDL.md \
  --docs-dir /app/example/specs \
  --root-element MAVLinkPacket \
  --test-data-dir /app/example/samples \
  --roundtrip-test-data \
  --max-iterations 5
```

Pass `--tlog /path/to/local.tlog` to extract real frames from your own capture, or `--skip-tlog-download` to generate CRC-verified `.bin` packets locally without fetching a `.tlog`.

#### Verifying the Container Image

You can override `--entrypoint` to check Daffodil or run the unit test suite inside the built image:

```bash
docker run --rm --entrypoint daffodil dfdl-agent-author:latest --version

docker run --rm \
  --entrypoint pytest \
  -v "$(pwd)/tests:/app/tests:ro" \
  dfdl-agent-author:latest tests/
```

## Running Unit Tests

```bash
uv run pytest tests/

# Offline / without LangSmith network access:
LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false uv run pytest tests/
```
