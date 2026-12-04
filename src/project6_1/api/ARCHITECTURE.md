# `src/project6_1/api/` — FastAPI Web & Streaming Layer

Primary/driving HTTP adapter exposing the hexagonal RAG, document ingestion, GitHub MCP Q&A, LangSmith feedback, and operations APIs, plus mounting the static web frontend (`frontend/`).

## Files & Symbols

| File | Responsibility | Key Symbols |
| :--- | :--- | :--- |
| `app.py` | FastAPI factory, lifespan (logging + LangSmith init/flush), CORS, timing middleware, static frontend mount, Uvicorn runner | `create_app`, `app`, `run_server`, `DEFAULT_FRONTEND_DIR` |
| `routes.py` | `/api/v1/*` REST & SSE endpoints and domain exception-to-HTTP mapping | `router`, `health`, `config_summary`, `chat`, `chat_stream`, `feedback`, `list_documents`, `upload_document`, `ingest_url`, `github_ask`, `evaluation_history`, `error_response_for` |
| `services.py` | Lazy DI container and RAG/ingestion/MCP/eval orchestrator | `AppState`, `RagPipelineService` |
| `schemas.py` | Strict Pydantic v2 request/response models | `ChatRequest`, `ChatResponse`, `SourceChunk`, `FeedbackRequest`, `IngestResponse`, `GitHubAskRequest`, `HealthResponse`, `ConfigSummaryResponse` |
| `__init__.py` | Public API re-exports | `app`, `create_app`, `run_server`, `AppState`, `RagPipelineService` |
