<div align="center">

# Hexagonal RAG Engine

A RAG backend in Python. Point it at your documents, ask questions in plain language, and get answers back with the sources they came from.

It uses a hexagonal (ports and adapters) architecture, so swapping the AI provider (Gemini, OpenAI, Cohere, etc.) is a one line change in `.env`, not a rewrite.

[![CI](https://github.com/imranshahadat/hexagonal-rag-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/imranshahadat/hexagonal-rag-engine/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Types: pyright strict](https://img.shields.io/badge/types-pyright_strict-blue)](https://microsoft.github.io/pyright/)
[![Tests](https://img.shields.io/badge/tests-184-brightgreen)](tests/)

</div>

## What is this?

Most teams have a lot of documents: reports, contracts, policies, manuals. Finding anything in them is slow, and usually nobody knows which file has the answer.

A RAG system (Retrieval-Augmented Generation) tries to fix that. It reads your documents ahead of time and stores them in a vector database. When you ask a question, it searches for the few paragraphs that are actually relevant, then asks an AI model to write an answer using only those paragraphs. You get the sources back with the answer, so you can check it instead of trusting it blindly.

This project is one of those, packaged as a small web service. You upload a PDF or Word file (or give it a URL), and then ask questions from a browser page, a REST API, or the terminal. There is also an evaluation harness that grades answer quality automatically, since "the AI said so" is not a QA process.

About the name: "hexagonal" is an architecture style where the core of the application knows nothing about the outside world. Every external service (chat model, embedder, vector database, Redis) sits behind a small interface, called a port, and each vendor plugs into it with its own adapter. The useful consequence is that moving from Gemini to OpenAI, or to an in-memory fake for tests, is one line in the config. The class diagram near the bottom of this page shows the whole plug system on one page.

If you are reviewing this project quickly, the places I would look are:

1. the architecture map below, and the [class diagram](#class-diagram-ports--adapters)
2. `tests/` (184 tests, run on every push by GitHub Actions, with `pyright` strict type checking)
3. `src/project6_1/core/security/` (SSRF-hardened uploads, prompt-injection scanning, secret redaction)
4. `deep_evals_matric/` (automated grading of real answers)

## What it does

- Accepts PDF (including scanned pages, via OCR), DOCX, TXT, MD, CSV/TSV, JSON and HTML, either as a file upload or from a URL
- Answers questions using retrieved chunks and returns the sources with each answer
- Can stream answers over SSE instead of making you wait for the full response
- Lets you restrict retrieval with metadata filters, for example only chunks from `report.pdf` or only from page 3 onward
- Talks to 6 chat providers (`gemini`, `openai`, `openrouter`, `cohere`, `vercel`, and a `fake` stub used in tests) and 4 embedding providers (`gemini`, `vercel`, `cohere`, `openrouter`), chosen from config
- Caches answers semantically in Redis, so repeated or similar questions skip retrieval and generation completely
- Caches embeddings in-process (LRU), and can optionally compress long questions with a cheap model before searching
- Checks every retrieved chunk for prompt injection and redacts secrets before anything reaches the model
- Logs structured JSON with `structlog`, optionally traces to LangSmith, and runs health checks for Qdrant, Redis and the providers at startup
- Includes a read-only GitHub Q&A agent (via MCP) with allowlists and audit trails, for asking questions about your own repos

## The big picture

```mermaid
flowchart TB
    subgraph clients["Ways in"]
        direction LR
        UI["Web UI<br>(served at /)"]
        HTTP["HTTP clients<br>(curl, Postman, ...)"]
        CLI["Terminal CLIs<br>(scripts/chat.py ...)"]
    end

    subgraph app["API layer"]
        RT["FastAPI routes<br>/api/v1"]
        SVC["RagPipelineService<br>(application core)"]
        RT --> SVC
    end

    subgraph flow["What chat() does, in order"]
        direction LR
        F1["summarize"] --> F2["embed"] --> F3["cache lookup"] --> F4["Qdrant search"] --> F5["filter + rerank"] --> F6["sanitize + generate"]
    end

    subgraph ports["Ports (interfaces only, no vendor code)"]
        direction LR
        PL["BaseLLM"]
        PE["BaseEmbed"]
        PV["BaseVectorStore"]
        PR["BaseReranker"]
        PC["BaseSemanticCache"]
        PS["BaseQuerySummarizer"]
        PF["BaseMetadataFilterBuilder"]
    end

    subgraph infra["Adapters (picked by .env)"]
        direction LR
        AL["gemini / openai / openrouter<br>/ cohere / vercel / fake"]
        AE["gemini / vercel / cohere<br>/ openrouter (+ LRU)"]
        AV["QdrantVectorStore"]
        AR["CohereReranker"]
        AC["RedisSemanticCache"]
        ASu["LLMQuerySummarizer"]
        AF["QdrantFilterBuilder"]
    end

    subgraph ext["External services"]
        direction LR
        XL[("LLM / embed APIs")]
        XQ[("Qdrant")]
        XR[("Redis")]
    end

    UI --> RT
    HTTP --> RT
    CLI --> SVC
    SVC --> flow
    flow --> ports
    ports --> infra
    AL --> XL
    AE --> XL
    ASu --> XL
    AR --> XL
    AV --> XQ
    AC --> XR
```

To make the flow concrete, here is what happens when you ask "What was the revenue in Q2?":

1. The question arrives from the web UI, curl, or `scripts/chat.py`.
2. If it is enabled, a cheap model compresses the question to its searchable core.
3. The question is turned into a vector (embeddings are cached in-process).
4. The semantic cache is checked first. If a similar question was answered recently, the stored answer comes back in milliseconds and nothing else runs.
5. Otherwise Qdrant does a hybrid search (dense vectors plus RRF fusion) over the indexed chunks, with any metadata filters you passed applied.
6. Cohere reranks the candidates down to `top_k`, and each chunk is then sanitized: injection attempts are flagged and secrets are redacted.
7. The LLM writes an answer using only those chunks. The response includes the answer, the list of source chunks, and cost/latency metadata.

Uploads follow a similar path: the file is verified (magic bytes and size limit), parsed (tables, text, OCR for scanned pages), split into overlapping chunks, embedded in batches, and indexed into Qdrant. If indexing fails halfway, the partial writes are rolled back.

## Tech stack

| Layer | Choice |
| --- | --- |
| Language | Python 3.12 |
| Package manager | `uv` |
| API | FastAPI + Uvicorn |
| Vector database | Qdrant (hybrid dense + RRF search) |
| Semantic cache | Redis / Redis Stack (RediSearch KNN) |
| Chat providers | Gemini, OpenAI, OpenRouter, Cohere, Vercel AI Gateway, `fake` |
| Embeddings | Gemini, Vercel, Cohere, OpenRouter |
| Reranker | Cohere |
| Observability | `structlog`, LangSmith (optional) |
| Evaluation | DeepEval + GEval harness (`deep_evals_matric/`) |
| Quality gates | pytest, pyright (strict), ruff, GitHub Actions |

## Project layout

```
src/project6_1/
├── api/                 FastAPI app: routes, schemas, RagPipelineService
├── core/                config, DI providers, exceptions, logging, retries, security
├── domains/
│   ├── interfaces/          the ports. Pure Python, zero vendor imports.
│   └── infrastructure/      the adapters, one per vendor, plus factories.
└── evaluation/          the real-pipeline agent used by the eval harness
deep_evals_matric/      standalone evaluation CLI (DeepEval + GEval)
scripts/                terminal tools: chat.py, upload.py, github_chat.py, ...
frontend/               the web UI served at /
tests/                  unit / integration / deepeval suites
golden_dataset/         golden evaluation datasets
docs/                   deeper guides (map below)
```

## Getting started

You need macOS or Linux (Windows works under WSL) and `git`. That is all: `make setup` installs `uv` and Python 3.12 for you if they are missing.

### 1. Clone and bootstrap

```bash
git clone https://github.com/imranshahadat/hexagonal-rag-engine
cd hexagonal-rag-engine
cp example.env .env
# edit .env: set the API key for every provider you plan to use
make setup
```

### 2. Check the setup

```bash
make verify                    # prints the Python version and interpreter in use
uv run python -m project6_1    # startup health checks: Qdrant, Redis, providers
```

### 3. Start the stack

For a plain local run you need Qdrant and Redis reachable somewhere. The easiest way is to start just those two with Docker:

```bash
docker compose up qdrant redis -d   # storage services only
uv run project6-api                 # API + web UI on http://localhost:8000
```

Then open `http://localhost:8000/` for the chat UI, or `http://localhost:8000/docs` for the interactive API docs.

Alternatively, run the whole thing in Docker:

```bash
docker compose up                   # qdrant + redis + app
docker compose run --rm tests       # run the test suite inside the same stack
```

### 4. Feed it documents

```bash
uv run python scripts/upload.py ./mydoc/report.pdf --index
uv run python scripts/upload.py "https://example.com/annual-report.pdf" --index
```

### 5. Ask something

```bash
uv run python scripts/chat.py -q "What is the revenue?"
# or open http://localhost:8000/ and type in the chat window
```

> [!NOTE]
> If you change `EMBED_PROVIDER` or an embedding model after indexing, you have to re-index. Vectors from different models do not mix.

### Things to be aware of

- `make run` still points at an old entry file (`src/app/main.py`) and fails. Use `make run ENTRY=scripts/chat.py` for the CLI, or `uv run project6-api` for the server.
- The Python package is still called `project6-1` (import `project6_1`) from an earlier iteration. Renaming it end to end is on the list.
- In Docker, the `app` service currently runs the health checks and exits. If you want a containerized server, repoint its `command:` at the API server.

## Talking to the API

All endpoints live under `/api/v1`.

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/health` | service + dependency health |
| GET | `/config` | redacted summary of the active configuration |
| POST | `/chat` | ask a question, get an answer + sources |
| POST | `/chat/stream` | same, streamed as SSE |
| POST | `/documents/upload` | upload a file, parse, split, index |
| POST | `/documents/ingest-url` | fetch a URL (SSRF-validated) and ingest |
| GET | `/documents` | list staged documents |
| POST | `/feedback` | rate an answer (thumbs up/down) |
| POST | `/github/ask` | ask the read-only GitHub MCP agent |
| GET | `/evaluations/history` | past evaluation runs |

A few curl examples:

```bash
# upload + index a local file
curl -X POST http://localhost:8000/api/v1/documents/upload \
  -F "file=@./report.pdf" -F "index=true"

# ask a question
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the revenue?", "top_k": 5}'

# restrict retrieval to one source file
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the revenue?", "filter": {"source": {"op": "eq", "value": "report.pdf"}}}'
```

Filterable fields come from the `METADATA_FILTER_FIELDS` allowlist (`source`, `file_type`, `kind`, `page` by default). Supported operators include `eq`, `neq`, `in`, `gt`, `gte`, `lt`, `lte`.

## Terminal tools

| Script | Purpose |
| --- | --- |
| `scripts/chat.py` | interactive RAG chat, with `/filter`, `/sources`, `/topk`, `/cache` commands |
| `scripts/upload.py` | stage + parse + index files or URLs |
| `scripts/github_chat.py` | read-only GitHub Q&A through the MCP agent |
| `scripts/verify_*.py` | smoke checks (LangSmith, Gemini, reranker, ...) |

## Configuration

`example.env` is the full commented reference. These are the variables people change most:

| Variable | What it controls |
| --- | --- |
| `APP_ENV` | `dev` allows localhost defaults; `staging`/`prod` refuse to start without real `QDRANT_URL` + `REDIS_URL` |
| `LLM_PROVIDER` / `LLM_MODEL` | which chat adapter and model answer questions |
| `EMBED_PROVIDER` | which embedding adapter is used (re-index after changing) |
| `RERANKER_PROVIDER` | reranker choice; `RERANK_TOP_K` tunes precision/recall |
| `USE_HYBRID_SEARCH` / `HYBRID_FETCH_K` | dense + RRF hybrid retrieval |
| `CACHE_ENABLED` / `CACHE_SIMILARITY_THRESHOLD` | semantic cache behavior (default 0.92 similarity) |
| `INGEST_*` | chunk size/overlap, OCR, upload size limit |
| `LANGSMITH_TRACING` | turn on LangSmith trace export |

## Adding your own provider

Since everything goes through ports, a new provider is one adapter class plus one registry entry. The application core does not change. `INTEGRATION_GUIDE.md` walks through a complete worked example (adding Anthropic/Claude), and each port under `src/project6_1/domains/interfaces/` documents its contract.

## Tests and quality

- 184 tests in total: `tests/unit/` has 166 (hermetic, fake providers), `tests/integration/` has 5 (offline upload, indexing, search and rollback), and `tests/test_mcp_agent.py` has 13 (GitHub-agent guards against fakes). Run them with `make test`.
- `tests/deepeval/` holds a commented-out DeepEval suite. Enable it when you have real provider keys.
- Type checking runs `pyright` in strict mode, and linting/formatting is `ruff`. `make check` does both plus the tests.
- CI runs lint, format, strict typecheck and tests on every push to `main`.

## Checking answer quality

`deep_evals_matric/` runs the real production pipeline against golden datasets (`golden_dataset/`) and grades retrieval, generation, security and latency with DeepEval/GEval metrics. It deals with judge-API rate limits (backoff, RPM pacing, circuit breaker) and keeps a run history in `results/`. The full guide is in `docs/DEEPEVAL_RAG_EVALS_GUIDE.md`.

## Documentation map

| Doc | What's inside |
| --- | --- |
| [ARCHITECTURE.md](ARCHITECTURE.md) | every directory and design decision, in detail |
| [INTEGRATION_GUIDE.md](INTEGRATION_GUIDE.md) | how to add providers/adapters, with a worked Anthropic example |
| [docs/DEEPEVAL_RAG_EVALS_GUIDE.md](docs/DEEPEVAL_RAG_EVALS_GUIDE.md) | running and interpreting evaluations |
| [docs/LANGSMITH_OBSERVABILITY.md](docs/LANGSMITH_OBSERVABILITY.md) | tracing setup |
| [FIXES.md](FIXES.md), [RAG_IMPROVEMENT_LOG.md](RAG_IMPROVEMENT_LOG.md) | logs of security and architecture fixes |

## Class diagram (ports & adapters)

![Class diagram: RagPipelineService depends on the port interfaces; vendor adapters implement them](docs/class-diagram.svg)

The source is [`docs/class-diagram.puml`](docs/class-diagram.puml). GitHub does not render PlantUML by itself, so the SVG is committed next to it. If you change an interface, edit the `.puml` and re-render it at [plantuml.com](https://www.plantuml.com/plantuml) or in any PlantUML plugin.

## License

Apache 2.0, see [LICENSE](LICENSE).
