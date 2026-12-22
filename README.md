# dfdl_agent_author

`dfdl_agent_author` is a LangChain, LangGraph, and Deep Agents pipeline for authoring, iteratively testing, reviewing, and evaluating Apache Daffodil DFDL schemas (`.dfdl.xsd`) with positive and negative TDML test suites (`.tdml`).

## Features

- **Iterative Build-Test-Review Loop**: A Deep Agents builder authors `.dfdl.xsd` and `.tdml` files inside an isolated ephemeral `build/<run_id>/` directory, compiles and tests them interactively with Apache Daffodil, and hands off to a deterministic `test_node` and guardrail-enforced `review_node`.
- **Anti-Reward-Hacking Guardrails**: Enforces positive and negative TDML coverage, `ignoreUnexpectedWarnings="false"`, non-trivial expected error assertions, round-trip parsing/unparsing, anti-deletion across iterations, and SHA-256 tamper checks on read-only `--locked-tdml` suites.
- **Dual-Collection DFDL RAG**: Mines Apache Daffodil's own `.tdml` corpus into separate **DFDL idiom examples** and **Schema Definition Error (SDE) anti-patterns** indexed with zero-dependency BM25 (plus optional FAISS hybrid RRF).
- **Read-Only Reference Spec Reader**: Indexes `--docs-dir` folders containing PDFs (with `pdfplumber` table extraction + `pypdf` fallback), DOCX, HTML, Markdown, CSV, JSON, and XML files under strict size/read limits.
- **Raw Capture Smoke Testing**: Parses (and optionally byte-compares round-trip unparsing for) raw `.bin`, `.dat`, and `.txt` files via `--test-data-dir` and `--roundtrip-test-data`.
- **Deep Agents Skills & LangSmith Integration**: Imports local `SKILL.md` skills via `--skill`, loads `.env` defaults, traces runs to LangSmith, and runs offline or LangSmith-backed held-out evaluations.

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
│   │   ├── config.py            # .env loader, AppSettings, LangSmith RunnableConfig builder
│   │   ├── state.py             # LangGraph DFDLGraphState & ReviewDecision models
│   │   ├── doc_tools.py         # Read-only reference doc catalog & LangChain tools
│   │   ├── nodes.py             # build_node, test_node, review_node, hitl_node, tool factories
│   │   ├── graph.py             # Compiled LangGraph state machine & routing
│   │   └── cli.py               # Main CLI entrypoint (python -m agent.cli)
│   └── evals/
│       ├── dataset_builder.py   # Leak-free EvalTask builder & hidden oracle TDML materializer
│       └── run_evals.py         # Local & LangSmith held-out evaluation harness
├── tests/
│   ├── daffodil/                # test_runner.py, test_tdml_parser.py, test_rag.py, test_guardrails.py
│   ├── agent/                   # test_agent.py, test_doc_tools.py
│   └── evals/                   # test_evals.py
├── data/
│   ├── raw/daffodil/            # Read-only Apache Daffodil git submodule
│   ├── processed/               # rag_corpus.jsonl, eval_heldout.jsonl, eval_tasks.jsonl
│   └── index/                   # Persisted DFDLKnowledgeBase index
├── build/                       # Ephemeral per-run schemas, parsers, traces (gitignored)
└── env.example.txt              # Copy to .env
```

## Prerequisites & Setup

1. **Install Apache Daffodil CLI** (3.9.0+ recommended) and ensure `daffodil` is on your `PATH`, or point `DAFFODIL_BIN` / `--daffodil-bin` to the binary.
2. **Create a Python virtual environment** (Python 3.11+) and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate

# Core pipeline
pip install langchain langgraph deepagents langsmith pydantic lxml python-dotenv

# Model provider(s) you plan to use
pip install langchain-openai          # Local llama.cpp / vLLM / Ollama or OpenAI
pip install langchain-google-genai    # Google Gemini (google_genai:...)
pip install langchain-anthropic       # Anthropic Claude (anthropic:...)

# Reference document extraction (--docs-dir)
pip install pdfplumber pypdf python-docx beautifulsoup4

# Optional: vector search + unit tests
pip install faiss-cpu pytest
```

3. **Configure `.env`**:

```bash
cp env.example.txt .env
```

Edit `.env` with your model provider, Daffodil binary path, and optional LangSmith credentials. Configuration precedence is: **CLI flags > existing shell environment > `.env` file**.

- **Local OpenAI-compatible server** (llama.cpp, vLLM, Ollama): set `DFDL_BUILDER_MODEL`, `DFDL_CRITIC_MODEL`, `DFDL_BASE_URL=http://localhost:8080/v1`, and `OPENAI_API_KEY=local-not-needed`.
- **Cloud provider**: comment out `DFDL_BASE_URL` / `OPENAI_BASE_URL` and use LangChain's `provider:model` format with an underscore (for example `DFDL_BUILDER_MODEL=google_genai:gemini-2.5-flash` with `GOOGLE_API_KEY=...`, or `openai:gpt-4o` with `OPENAI_API_KEY=...`).

## Building the DFDL RAG & Evaluation Corpus

Add Apache Daffodil as a read-only git submodule, split its TDML corpus into leak-free RAG (80%) and held-out evaluation (20%) sets, and build the index:

```bash
git submodule add https://github.com/apache/daffodil.git data/raw/daffodil

PYTHONPATH=src python -m daffodil.tdml_parser \
  --daffodil-dir data/raw/daffodil \
  --out-dir data/processed \
  --eval-ratio 0.2

PYTHONPATH=src python -m daffodil.rag \
  --corpus data/processed/rag_corpus.jsonl \
  --index-dir data/index
```

If you skip indexing, `agent.cli` falls back to loading `data/processed/rag_corpus.jsonl` in memory (or runs with an empty knowledge base if neither exists).

## Running the Agent CLI

### Minimal Inline Spec

```bash
PYTHONPATH=src python -m agent.cli \
  --spec "4-byte big-endian unsigned int length followed by UTF-8 payload" \
  --root-element Packet
```

### Full Spec with Reference Docs, Skills, Locked TDML, and Raw Sample Data

```bash
PYTHONPATH=src python -m agent.cli \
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
| `--spec` / `--spec-file` | — | Inline specification text or path to a spec file (one required) |
| `--root-element` | — | DFDL root element name |
| `--docs-dir` (repeatable) | `DFDL_DOCS_DIRS` | Read-only folders of PDF/DOCX/HTML/MD/TXT/CSV/JSON/XML reference specs |
| `--skill` (repeatable) | `DFDL_SKILLS` | `SKILL.md` file, single skill folder, or parent skills directory |
| `--locked-tdml` (repeatable) | — | Read-only ground-truth `.tdml` suites enforced and SHA-256 verified |
| `--test-data-dir` (repeatable) | `DFDL_TEST_DATA_DIRS` | Folders of raw `.bin`/`.dat`/`.txt` captures to smoke-test via `daffodil parse` |
| `--roundtrip-test-data` | `DFDL_TEST_DATA_ROUNDTRIP` | Also run `daffodil unparse` and byte-compare raw sample outputs |
| `--sample` (repeatable) | — | Inline sample input strings passed as authoring hints |
| `--build-dir` | — | Ephemeral output directory (default: `build/run_<UTC_timestamp>`) |
| `--daffodil-bin` | `DAFFODIL_BIN` | Path to the Apache Daffodil CLI binary |
| `--builder-model` / `--critic-model` | `DFDL_BUILDER_MODEL` / `DFDL_CRITIC_MODEL` | LLM identifiers for the Build DeepAgent and Review Critic |
| `--base-url` / `--api-key` | `DFDL_BASE_URL` / `OPENAI_API_KEY` | OpenAI-compatible endpoint and API key |
| `--langsmith-project` / `--no-tracing` | `LANGSMITH_PROJECT` / `LANGSMITH_TRACING` | Override LangSmith project or disable tracing for a run |
| `--non-interactive` | — | Automatically abort on HITL pause instead of prompting in the terminal |
| `--env-file` | — | Path to `.env` file (default: `.env`) |

### Human-in-the-Loop (HITL) & Outputs

If the schema is not approved within `--max-iterations`, the graph pauses at `hitl_node` and prompts you to `[r]etry` with guidance (adding 2 iterations), `[a]pprove`, or `[q]uit` (or aborts automatically with `--non-interactive`).

On completion, the CLI prints a JSON summary to stdout (`status`, `iteration`, `build_dir`, `schema_path`, `tdml_path`, `skills_loaded`, `docs_dirs`, `sample_smoke_total`, `sample_smoke_passed`, `langsmith_project`) and exits `0` on `approved` or `1` otherwise.

You can run Daffodil directly against the generated schema:

```bash
daffodil parse -s build/<run_id>/schema.dfdl.xsd -r Header ./samples/capture_01.bin -o out.xml
daffodil unparse -s build/<run_id>/schema.dfdl.xsd -r Header out.xml -o roundtrip.bin
diff -s ./samples/capture_01.bin roundtrip.bin
```

## Running Evaluations

Generate leak-free held-out benchmark tasks from `data/processed/eval_heldout.jsonl`:

```bash
PYTHONPATH=src python -m evals.dataset_builder \
  --heldout data/processed/eval_heldout.jsonl \
  --out data/processed/eval_tasks.jsonl \
  --require-negatives \
  --limit 25
```

Then run either the local evaluation suite (`evals.run_evals.run_eval_suite`, which writes `build/<eval_run_id>/eval_report.json`) or sync tasks to LangSmith and run an experiment (`sync_tasks_to_langsmith_dataset` + `run_langsmith_eval`).

## Running Unit Tests

```bash
PYTHONPATH=src pytest tests/
```
