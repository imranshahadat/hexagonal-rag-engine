# `src/project6_1/domains/infrastructure/` — Infrastructure Adapters Layer

## Purpose
Contains all concrete vendor adapters, registry-driven factories, API-key validating builders, orchestration services, and the guarded GitHub MCP agent implementing the abstract ports defined in `src/project6_1/domains/interfaces/`.

## Subdirectories

| Directory | Port(s) Implemented | Concrete Providers / Components | Documentation |
| :--- | :--- | :--- | :--- |
| `llm/` | `BaseLLM`, `BaseQuerySummarizer` | `FakeLLM`, `OpenAILLM`, `OpenRouterLLM`, `GeminiChatModel`, `CohereLLM`, `VercelRouterLLM`, `LLMQuerySummarizer`, plus unregistered `novitia_chat.py` | [`llm/ARCHITECTURE.md`](./llm/ARCHITECTURE.md) |
| `embed/` | `BaseEmbed` | `GeminiEmbeddingModel`, `VercelEmbeddingModel`, `CohereEmbeddingModel`, `OpenRouterEmbeddingModel`, `CachedEmbed` LRU decorator | [`embed/ARCHITECTURE.md`](./embed/ARCHITECTURE.md) |
| `vector_store/` | `BaseVectorStore`, `BaseMetadataFilterBuilder` | `QdrantVectorStore`, `QdrantFilterBuilder` | [`vector_store/ARCHITECTURE.md`](./vector_store/ARCHITECTURE.md) |
| `reranker/` | `BaseReranker` | `CohereReranker` | [`reranker/ARCHITECTURE.md`](./reranker/ARCHITECTURE.md) |
| `cache/` | `BaseSemanticCache` | `RedisSemanticCache` (RediSearch KNN + bounded SCAN fallback) | [`cache/ARCHITECTURE.md`](./cache/ARCHITECTURE.md) |
| `ingestion/` | `BaseLoader`, `BaseSplitter` | `stage_upload`, `PdfLoader`, `DocxLoader`, `TextLoader`, `JsonLoader`, `CsvLoader`, `HtmlLoader`, `RecursiveSplitter`, `IngestionService` | [`ingestion/ARCHITECTURE.md`](./ingestion/ARCHITECTURE.md) |
| `mcp_github/` | MCP client/agent protocols | `GitHubMcpClient`, `GitHubQAAgent`, `GeminiSdkModel`, `scanner.py` (plus duplicate `guard.py`) | [`mcp_github/ARCHITECTURE.md`](./mcp_github/ARCHITECTURE.md) |
| `shared/` | Shared adapter helpers | `convert_message_to_langchain`, `extract_text_from_content` | [`shared/ARCHITECTURE.md`](./shared/ARCHITECTURE.md) |

## Connections & Data Flow
- **Upstream callers:** `core/dependency/providers.py`, `evaluation/bootstrap.py`, `deep_evals_matric/bootstrap.py`, `scripts/*`, and `tests/*`.
- **Downstream calls:** `core/*` (`config`, `exceptions`, `logging`, `resilience`), `domains/interfaces/*`, and vendor SDKs (`langchain-openai`, `langchain-google-genai`, `langchain-cohere`, `cohere`, `qdrant-client`, `redis`, `pymupdf`, `python-docx`, `pytesseract`, `pillow`, `fastmcp`, `google-genai`, `numpy`).

## How to Run
```bash
# Run all offline infrastructure unit + integration tests
uv run pytest tests/unit tests/integration -v

# Run full offline smoke test across every infrastructure adapter
uv run python scripts/verify_all.py
```
