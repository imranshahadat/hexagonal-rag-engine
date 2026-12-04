# Graph Report - llm_fabric_errors  (2026-12-04)

## Corpus Check
- 228 files · ~180,161 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 8 file(s) not represented in the graph (top: (none) 5, .env 1, .example 1)

## Summary
- 2649 nodes · 6147 edges · 129 communities (90 shown, 39 thin omitted)
- Extraction: 90% EXTRACTED · 10% INFERRED · 0% AMBIGUOUS · INFERRED: 606 edges (avg confidence: 0.92)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `50223121`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- Evaluation Results & History
- Evaluation CLI & Bootstrap
- typing
- Metadata Filter Builder
- Corpus & Operations Docs
- Architecture & Agent Skills
- security/guard.py
- .ask
- Hexagonal Architecture Specs
- metrics.py
- Ingestion Loaders & Factory
- RecursiveSplitter
- Docker Compose Services
- MCP Agent Unit Tests
- Query Summarizer & Tests
- verify_gemini.py
- Evaluation Pipeline & Aggregation
- llm.py
- Text & CSV Loaders
- ingestion/upload.py
- Root MCP Agent Tests
- services.py
- Provider Failure Tests
- observability/__init__.py
- Message
- qdrant_store.py
- test_ingestion_service.py
- mcp_github/agent.py
- RAG Requirements & Resume
- mcp_github/guard.py
- with
- AppSettings
- build_embed
- UN Afghanistan Report (S/2026/728)
- IngestionService
- Tenacity Retry Logic
- AppSettings
- get_settings
- Vector Store Port Contracts
- Semantic Cache Unit Tests
- cd.yml
- check_vercel_embed.py
- with
- pdf_loader.py
- run_startup_health_checks
- RerankRequest
- Redis Cache Ping & Clear
- ci.yml
- .evaluate_case
- load_dataset
- pathlib
- _make_test_client
- Ingestion Pipeline Integration Tests
- available_rerankers
- MCP Client Test Doubles
- SpanHandle
- run_live_smoke
- ServiceDep
- MetricRunResult
- Semantic Cache Lookup
- langsmith.py
- updates
- env
- publish-image
- QdrantVectorStore
- release
- steps
- HTML Content Parser
- pdf_loader.py
- steps
- DOCX Document Loader
- test_observability.py
- chat.py
- evaluation/agent.py
- resilience.py
- _RecordingLangSmithClient
- collections_abc
- sanitize_payload
- .__init__
- _isolate_config_env
- Embedding Test Stubs
- settings.py
- deep_evals_matric/bootstrap.py
- live-observability-smoke
- sys
- test
- deep_evals_matric/evaluation/__init__.py
- .astream
- Docker Helper Script
- Project Package Config
- LangSmith Observability & Monitoring Guide
- trace_scope
- app.js
- uuid
- asyncio
- environment
- on
- routes.py
- PromptTemplateRef
- AppState
- build_generator_metric_factories
- docker
- BaseVectorStore
- ingest_demo.py
- hygiene
- ConcreteEmbedModel
- .__init__
- get_logger
- build_github_agent
- test_gemini_embed.py
- FakeLLM
- _InMemoryStore
- ResultsError
- MetricStats
- settings
- CaseRecord
- `src/project6_1/api/` — FastAPI Web & Streaming Layer

## God Nodes (most connected - your core abstractions)
1. `AppSettings` - 163 edges
2. `LLMError` - 54 edges
3. `Message` - 49 edges
4. `get_settings()` - 48 edges
5. `RedisSemanticCache` - 45 edges
6. `Document` - 40 edges
7. `trace_span()` - 40 edges
8. `SourceFile` - 38 edges
9. `get_logger()` - 37 edges
10. `RagPipelineService` - 36 edges

## Surprising Connections (you probably didn't know these)
- `Secret & PII Redaction` --references--> `trace_span()`  [INFERRED]
  docs/LANGSMITH_OBSERVABILITY.md → src/project6_1/core/observability/langsmith.py
- `Recommended LangSmith Monitoring Dashboards` --references--> `LLMRateLimitError`  [INFERRED]
  docs/LANGSMITH_OBSERVABILITY.md → src/project6_1/core/exceptions/llm.py
- `2. Coverage of All 20 LangSmith Observability Data Points` --references--> `PipelineRagAgent`  [INFERRED]
  docs/LANGSMITH_OBSERVABILITY.md → src/project6_1/evaluation/agent.py
- `2. Coverage of All 20 LangSmith Observability Data Points` --references--> `resolve_prompt_template()`  [INFERRED]
  docs/LANGSMITH_OBSERVABILITY.md → src/project6_1/core/observability/langsmith.py
- `2. Coverage of All 20 LangSmith Observability Data Points` --references--> `record_batch_eval_feedback()`  [INFERRED]
  docs/LANGSMITH_OBSERVABILITY.md → src/project6_1/core/observability/langsmith.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Enterprise Agentic RAG & LLMOps Platform Architecture Stack** — mydoc_imran_enterprise_agentic_rag_llmops_platform, mydoc_imran_langgraph_mcp_stack, mydoc_imran_langsmith_observability, mydoc_imran_ai_guardrails_pydantic, mydoc_imran_llm_evaluation [EXTRACTED 1.00]
- **Hexagon of NFR Engineering Pillars** — mydoc_rag_application_requirements_clarification_worksheet_nfr_scalability, mydoc_rag_application_requirements_clarification_worksheet_nfr_performance, mydoc_rag_application_requirements_clarification_worksheet_nfr_consistency, mydoc_rag_application_requirements_clarification_worksheet_nfr_security, mydoc_rag_application_requirements_clarification_worksheet_nfr_reliability, mydoc_rag_application_requirements_clarification_worksheet_nfr_availability [EXTRACTED 1.00]
- **Zero-Dependency Hexagonal Domain Ports** — src_project6_1_domains_interfaces_embed_architecture_baseembed, src_project6_1_domains_interfaces_ingestion_architecture_baseloader, src_project6_1_domains_interfaces_ingestion_architecture_basesplitter, src_project6_1_domains_interfaces_llm_architecture_basellm, src_project6_1_domains_interfaces_metadata_filter_architecture_basemetadatafilterbuilder, src_project6_1_domains_interfaces_query_summarizer_architecture_basequerysummarizer, src_project6_1_domains_interfaces_reranker_architecture_basereranker, src_project6_1_domains_interfaces_semantic_cache_architecture_basesemanticcache, src_project6_1_domains_interfaces_vector_store_architecture_basevectorstore [EXTRACTED 1.00]
- **Hexagonal Platform Layer Architecture** — src_project6_1_architecture_project61package, src_project6_1_core_architecture_corelayer, src_project6_1_domains_architecture_domainlayer, src_project6_1_domains_infrastructure_architecture_infrastructurelayer [EXTRACTED 1.00]
- **Interactive RAG Query Pipeline (scripts/chat.py)** — scripts_architecture_ragchat, src_project6_1_domains_interfaces_query_summarizer_architecture_basequerysummarizer, src_project6_1_domains_interfaces_embed_architecture_baseembed, src_project6_1_domains_interfaces_semantic_cache_architecture_basesemanticcache, src_project6_1_domains_interfaces_vector_store_architecture_basevectorstore, src_project6_1_domains_interfaces_metadata_filter_architecture_parse_filter_conditions, src_project6_1_domains_interfaces_reranker_architecture_basereranker, src_project6_1_domains_interfaces_llm_architecture_basellm [EXTRACTED 1.00]
- **Modular Dual-Plane RAG Evaluation Architecture** — deep_evals_matric_evals_architecture_guide_dual_plane_config, deep_evals_matric_evaluation_architecture_stage_engine, deep_evals_matric_evaluation_architecture_judge_resilience, deep_evals_matric_evals_architecture_guide_lazy_metric_factory, deep_evals_matric_architecture_atomic_results_history [EXTRACTED 1.00]
- **Production RAG Evaluation Lifecycle** — mydoc_architecture_source_corpus, golden_dataset_architecture_golden_dataset, src_project6_1_evaluation_architecture_pipelineragagent, results_architecture_evaluation_results_store [EXTRACTED 1.00]
- **Production RAG Ingestion, Storage, Caching & Query Pipeline** — architecture_rag_ingestion_flow, agents_skills_rag_ingestion_skill_transactional_indexing, agents_skills_vector_store_cache_skill_qdrant_design_contracts, agents_skills_vector_store_cache_skill_redis_semantic_cache, fixes_cached_embed_lru, architecture_interactive_rag_query_flow [EXTRACTED 1.00]
- **Resilient Provider Adapter Execution Pattern** — src_project6_1_core_resilience_architecture_withretry, src_project6_1_core_exceptions_architecture_llmerrorclassification, src_project6_1_domains_infrastructure_llm_architecture_baselangchainllm, src_project6_1_domains_infrastructure_embed_architecture_baselangchainembed, src_project6_1_domains_infrastructure_reranker_architecture_baselangchainreranker [EXTRACTED 1.00]
- **Six Grave Violations Against Children in Afghanistan (S/2026/728)** — mydoc_n2622546_violation_recruitment_and_use, mydoc_n2622546_violation_killing_and_maiming, mydoc_n2622546_violation_sexual_violence, mydoc_n2622546_violation_attacks_schools_hospitals, mydoc_n2622546_violation_abduction, mydoc_n2622546_violation_denial_humanitarian_access [EXTRACTED 1.00]
- **Cross-Platform Defense-in-Depth Security Controls** — agents_skills_rag_ingestion_skill_upload_security_controls, agents_skills_mcp_github_agent_skill_six_stage_security_pipeline, agents_skills_mcp_github_agent_skill_rag_text_guards, fixes_structlog_redaction_processor, fixes_app_env_profile_guard [INFERRED 0.85]
- **End-to-End RAG Ingestion & Retrieval Pipeline** — src_project6_1_domains_infrastructure_ingestion_architecture_ingestionservice, src_project6_1_domains_infrastructure_embed_architecture_embedfactory, src_project6_1_domains_infrastructure_vector_store_architecture_qdrantvectorstore, src_project6_1_domains_infrastructure_reranker_architecture_rerankerfactory, src_project6_1_domains_infrastructure_cache_architecture_redissemanticcache [INFERRED 0.85]

## Communities (129 total, 39 thin omitted)

### Community 0 - "Evaluation Results & History"
Cohesion: 0.07
Nodes (31): _agent_label(), append_run_history(), _backup_history(), build_history_entry(), _discard_lock(), _extract_runs(), _get_int(), _get_number() (+23 more)

### Community 1 - "Evaluation CLI & Bootstrap"
Cohesion: 0.08
Nodes (15): _build_agent(), _build_parser(), _expand_datasets(), main(), _parse_stages(), _run(), _first_env(), JudgeConfig (+7 more)

### Community 2 - "typing"
Cohesion: 0.16
Nodes (5): make_llm_test_case(), check_keywords(), _parse_scoring_mode(), ScoringMode, TestCase

### Community 3 - "Metadata Filter Builder"
Cohesion: 0.07
Nodes (5): QdrantFilterBuilder, MetadataFilterError, parse_filter_conditions(), TestParseFilterConditions, TestQdrantFilterBuilder

### Community 4 - "Corpus & Operations Docs"
Cohesion: 0.06
Nodes (48): afghanistan_caac_s_2026_728_eval.json (Full RAG Benchmark), Curated Evaluation Datasets (golden_dataset/), Golden_Retriver.json (Retrieval-Only Benchmark), Imran.pdf (Resume / CV Corpus Document), n2622546.pdf (UN Security Council Report S/2026/728), RAG Application Requirements Clarification Worksheet.pdf, Source Corpus Documents (mydoc/), deep_evals_matric Production Evaluation Harness Delivery Notes (+40 more)

### Community 5 - "Architecture & Agent Skills"
Cohesion: 0.07
Nodes (28): Master Skill Router (llm-fabric-errors), LLM, Embedding & Reranker Providers Skill (llm-providers), LLM Provider Adapter Known Gotchas, Multi-Provider Adapter Extension Checklist, Guarded GitHub MCP Q&A Agent & Text Security Guards Skill (mcp-github-agent), RAG Text Security Guards (core/security/guard.py), RAG Eval Harness Extension Checklists, Modular RAG Evaluation Harness Skill (rag-evals) (+20 more)

### Community 6 - "security/guard.py"
Cohesion: 0.11
Nodes (13): InjectionScan, redact_secrets(), sanitize_chunks(), scan_injection(), test_accepts_public_https_url(), test_low_score_match_is_not_flagged(), test_redact_secrets_hides_known_shapes(), test_redact_secrets_leaves_normal_text_alone() (+5 more)

### Community 7 - ".ask"
Cohesion: 0.12
Nodes (7): AgentAnswer, args_policy_gate(), Audit, Budget, GitHubQAAgent, tool_fingerprint(), redact_secrets()

### Community 8 - "Hexagonal Architecture Specs"
Cohesion: 0.08
Nodes (34): src/ Application Source Root, main() Startup Health Entry Point, project6_1 Application Package, Core Cross-Cutting Layer (core/), AppSettings Configuration Model, LLMProviderEnum, DI Composition Root (providers.py), run_startup_health_checks() (+26 more)

### Community 9 - "metrics.py"
Cohesion: 0.10
Nodes (6): build_retrieval_metric_factories(), build_security_metric_factories(), build_judge_metric_factories(), calculate_deepeval_metrics(), _guess_category(), MetricCategory

### Community 10 - "Ingestion Loaders & Factory"
Cohesion: 0.13
Nodes (6): build_loader(), build_splitter(), BaseLoader, BaseSplitter, Chunk, IngestionResult

### Community 11 - "RecursiveSplitter"
Cohesion: 0.13
Nodes (12): RecursiveSplitter, make_document(), make_settings(), test_chunk_size_below_minimum_clamped(), test_consecutive_chunks_overlap(), test_empty_document_produces_no_chunks(), test_ids_are_stable_and_unique(), test_large_table_repeats_header_per_chunk() (+4 more)

### Community 12 - "Docker Compose Services"
Cohesion: 0.05
Nodes (43): build, depends_on, env_file, environment, ports, volumes, qdrant, redis (+35 more)

### Community 13 - "MCP Agent Unit Tests"
Cohesion: 0.11
Nodes (23): LoopLimits, FakeCandidate, FakeCount, FakeGeminiModel, FakeResponse, FakeUsage, _function_response_of(), make_agent() (+15 more)

### Community 14 - "Query Summarizer & Tests"
Cohesion: 0.08
Nodes (9): LLMQuerySummarizer, BaseLLM, BaseQuerySummarizer, SummarizedQuery, make_settings(), StubLLM, test_settings_defaults(), test_settings_env_overrides() (+1 more)

### Community 15 - "verify_gemini.py"
Cohesion: 0.60
Nodes (3): main(), _verify_chat(), _verify_embed()

### Community 16 - "Evaluation Pipeline & Aggregation"
Cohesion: 0.10
Nodes (21): RagAgentProtocol, aggregate_results(), _apply_mode_override(), _build_final_record(), _evaluate_one(), _iso(), _judge_model_name(), PipelineOptions (+13 more)

### Community 17 - "llm.py"
Cohesion: 0.07
Nodes (12): LLMAuthError, LLMConnectionError, LLMContextLengthError, LLMInvalidRequestError, LLMModelUnavailableError, LLMResponseParseError, ChatMessage, _convert_message_to_langchain() (+4 more)

### Community 18 - "Text & CSV Loaders"
Cohesion: 0.13
Nodes (9): rows_to_markdown(), CsvLoader, _decode(), HtmlLoader, JsonLoader, TextLoader, _TextLoaderBase, Document (+1 more)

### Community 19 - "ingestion/upload.py"
Cohesion: 0.09
Nodes (14): FileTooLargeError, IngestionError, UnsupportedFileTypeError, UploadStagingError, suffix_of(), _check_magic_bytes(), _check_size(), _is_public_host() (+6 more)

### Community 20 - "Root MCP Agent Tests"
Cohesion: 0.10
Nodes (23): FakeCandidate, FakeCount, FakeGeminiModel, FakeMcpClient, FakeResponse, FakeUsage, _function_response_of(), make_agent() (+15 more)

### Community 21 - "services.py"
Cohesion: 0.10
Nodes (17): Files & Symbols, ChatHistoryMessage, ChatRequest, ChatResponse, ConfigSummaryResponse, DocumentsListResponse, EvaluationHistoryResponse, FeedbackRequest (+9 more)

### Community 22 - "Provider Failure Tests"
Cohesion: 0.14
Nodes (16): LLMProviderEnum, test_generate_embedding_returns_float_vector(), make_settings(), test_chat_only_provider_rejected_for_embeddings(), test_dev_env_allows_localhost_defaults(), test_embed_without_api_key_raises_api_key_missing(), test_fake_llm_needs_no_key_and_echoes(), test_llm_registry_covers_every_enum_value() (+8 more)

### Community 23 - "observability/__init__.py"
Cohesion: 0.11
Nodes (15): Files & Symbols, `src/project6_1/core/observability/` — LangSmith Tracing & Observability, current_run_id(), flush_traces(), reset_langsmith_client(), _as_int(), compute_usage(), estimate_cost_usd() (+7 more)

### Community 24 - "Message"
Cohesion: 0.05
Nodes (13): _DemoTracedLLM, BaseLangChainLLM, _run_without_duplicate_trace(), _call_with_retry(), CohereLLM, available_providers(), OpenRouterLLM, OpenAILLM (+5 more)

### Community 25 - "qdrant_store.py"
Cohesion: 0.09
Nodes (10): Recommended LangSmith Monitoring Dashboards, _index_chunks(), IndexingError, EmbeddingDimensionMismatchError, VectorStoreError, VectorStoreProviderError, build_provider_adapter(), _resolve_attr() (+2 more)

### Community 26 - "test_ingestion_service.py"
Cohesion: 0.14
Nodes (22): stage_upload(), FakeEmbed, make_settings(), test_available_loaders_cover_document_families(), test_build_loader_rejects_unknown(), test_build_splitter_returns_configured_splitter(), test_ingest_and_index_embeds_and_upserts(), test_ingest_and_index_without_chunks_is_noop() (+14 more)

### Community 27 - "mcp_github/agent.py"
Cohesion: 0.11
Nodes (9): McpConnectionError, _matches(), public_system_instruction(), detect_shadowing(), GitHubMcpClient, _norm(), sanitize_description(), risk_scan() (+1 more)

### Community 28 - "RAG Requirements & Resume"
Cohesion: 0.09
Nodes (24): Agentic Coding & API Infrastructure, AI Guardrails & Pydantic Structured Outputs, Enterprise Agentic RAG & LLMOps Platform, FastAPI & AWS Cloud Services, Imran Ali, LangGraph & Model Context Protocol (MCP), LangSmith Tracing & Observability, Systematic LLM Evaluation (RAG & Hallucination Metrics) (+16 more)

### Community 29 - "mcp_github/guard.py"
Cohesion: 0.20
Nodes (4): InjectionScan, redact_secrets(), sanitize_chunks(), scan_injection()

### Community 30 - "with"
Cohesion: 0.12
Nodes (17): with, body, cache-dependency-glob, cache-from, cache-to, context, enable-cache, files (+9 more)

### Community 31 - "AppSettings"
Cohesion: 0.06
Nodes (8): AppSettings, LLMProviderError, BaseLangChainReranker, CohereReranker, build_reranker(), BaseReranker, TestSettingsLangSmithConfig, test_build_reranker_raises_on_unknown_provider()

### Community 32 - "build_embed"
Cohesion: 0.10
Nodes (6): FakeEmbed, CachedEmbed, BaseEmbed, CountingEmbed, test_cached_embed_evicts_least_recently_used(), test_cached_embed_skips_repeated_text()

### Community 33 - "UN Afghanistan Report (S/2026/728)"
Cohesion: 0.17
Nodes (23): Deprivation of Liberty & Juvenile Justice Gap, Convention on the Rights of the Child (CRC) & Optional Protocol, Country Task Force on Monitoring and Reporting (UNAMA & UNICEF), International Explosive Ordnance & Mine Clearance Treaties, Hizb-i Islami Gulbuddin, Islamic State in Iraq and the Levant-Khorasan (ISIL-K), Law on the Propagation of Virtue and the Prevention of Vice (21 August 2024), Afghanistan Multidimensional Humanitarian & Returnee Crisis (+15 more)

### Community 35 - "Tenacity Retry Logic"
Cohesion: 0.14
Nodes (11): LLMRateLimitError, _create_retry_decorator(), with_retry(), FailingLLM, test_retry_exhausts_attempts_and_reraises(), always_fails(), test_retry_skips_non_retryable_errors(), test_retry_succeeds_after_connection_error() (+3 more)

### Community 36 - "AppSettings"
Cohesion: 0.05
Nodes (10): LLMError, BaseLangChainEmbed, CohereEmbeddingModel, available_embed_providers(), GeminiEmbeddingModel, OpenRouterEmbeddingModel, VercelEmbeddingModel, _call_with_retry() (+2 more)

### Community 37 - "get_settings"
Cohesion: 0.07
Nodes (14): run_live(), get_settings(), reset_settings_cache(), get_llm(), get_query_summarizer(), get_semantic_cache(), reset_llm_cache(), reset_summarizer_cache() (+6 more)

### Community 38 - "Vector Store Port Contracts"
Cohesion: 0.15
Nodes (5): SearchQuery, SearchResult, VectorDocument, MemoryVectorStore, FakeVectorStore

### Community 39 - "Semantic Cache Unit Tests"
Cohesion: 0.11
Nodes (5): cache(), make_settings(), TestFailureHandling, TestStore, unit()

### Community 40 - "cd.yml"
Cohesion: 0.15
Nodes (12): concurrency, cancel-in-progress, group, env, IMAGE_NAME, REGISTRY, jobs, verify (+4 more)

### Community 41 - "check_vercel_embed.py"
Cohesion: 0.15
Nodes (4): _install_stub(), _StubOpenAIEmbeddings, _install_stub_sdk(), _remove_stub_sdk()

### Community 42 - "with"
Cohesion: 0.15
Nodes (13): with, cache-dependency-glob, cache-from, cache-to, context, enable-cache, load, name (+5 more)

### Community 43 - "pdf_loader.py"
Cohesion: 0.15
Nodes (3): document_id(), file_fingerprint(), sanitize_filename()

### Community 44 - "run_startup_health_checks"
Cohesion: 0.18
Nodes (6): lifespan(), configure_logging(), redact_sensitive(), main(), test_secret_shaped_values_in_messages_are_redacted(), test_sensitive_keys_are_redacted()

### Community 46 - "RerankRequest"
Cohesion: 0.06
Nodes (17): FakeReranker, main(), _verify(), RerankRequest, RerankResult, _AlwaysRateLimited, failing_reranker(), fake_reranker() (+9 more)

### Community 47 - "Redis Cache Ping & Clear"
Cohesion: 0.17
Nodes (3): RedisSemanticCache, TestClearAndPing, TestLookup

### Community 48 - "ci.yml"
Cohesion: 0.17
Nodes (11): concurrency, cancel-in-progress, group, jobs, quality, name, permissions, contents (+3 more)

### Community 50 - "load_dataset"
Cohesion: 0.22
Nodes (6): DatasetError, load_dataset(), load_dataset_from_source(), _load_eval_samples(), _load_test_cases(), _require_str()

### Community 51 - "pathlib"
Cohesion: 0.14
Nodes (5): check(), EchoSummaryLLM, FakeLLM, main(), run_offline()

### Community 52 - "_make_test_client"
Cohesion: 0.11
Nodes (6): _DeterministicEmbed, _FakeGitHubAgent, _make_test_client(), TestDocumentsAndGitHubMcp, TestFrontendAndSystemEndpoints, TestRagChatAndFeedback

### Community 53 - "Ingestion Pipeline Integration Tests"
Cohesion: 0.21
Nodes (8): HashEmbed, make_service(), paragraph(), test_chunk_metadata_flows_into_search_results(), test_index_failure_rolls_back_upserted_batches(), test_ingest_batch_size_settings_are_honored(), test_rollback_failure_does_not_mask_original_error(), test_upload_index_search_end_to_end()

### Community 56 - "MCP Client Test Doubles"
Cohesion: 0.17
Nodes (4): McpTool, FakeSession, FakeMcpClient, FakeSession

### Community 58 - "run_live_smoke"
Cohesion: 0.18
Nodes (11): run_live_smoke, on, push, workflow_dispatch, branches, tags, default, description (+3 more)

### Community 59 - "ServiceDep"
Cohesion: 0.08
Nodes (11): chat(), chat_stream(), config_summary(), evaluation_history(), feedback(), github_ask(), health(), ingest_url() (+3 more)

### Community 60 - "MetricRunResult"
Cohesion: 0.11
Nodes (8): apply_thresholds(), merge_results(), MetricRunResult, passes_threshold(), LatencyStage, run_metric_factories(), wants_injection_check(), AgentResponse

### Community 62 - "langsmith.py"
Cohesion: 0.14
Nodes (9): _config_fingerprint(), configure_langsmith(), _extract_prompt_text(), get_langsmith_client(), _hash_prompt(), _on_tracing_error(), record_batch_eval_feedback(), record_feedback() (+1 more)

### Community 63 - "updates"
Cohesion: 0.22
Nodes (8): interval, updates, directory, labels, open-pull-requests-limit, package-ecosystem, schedule, version

### Community 64 - "env"
Cohesion: 0.22
Nodes (9): APP_ENV, APP_VERSION, LANGSMITH_API_KEY, LANGSMITH_DEFAULT_TAGS, LANGSMITH_PROJECT, LANGSMITH_TRACING, QDRANT_URL, REDIS_URL (+1 more)

### Community 65 - "publish-image"
Cohesion: 0.22
Nodes (9): publish-image, image_digest, packages, name, needs, outputs, permissions, runs-on (+1 more)

### Community 67 - "release"
Cohesion: 0.22
Nodes (9): release, permissions, contents, if, name, needs, permissions, runs-on (+1 more)

### Community 69 - "steps"
Cohesion: 0.36
Nodes (9): steps, steps, steps, id, if, name, run, uses (+1 more)

### Community 71 - "pdf_loader.py"
Cohesion: 0.14
Nodes (4): DocumentLoadError, _inside_any_table(), _pad(), PdfLoader

### Community 72 - "steps"
Cohesion: 0.46
Nodes (8): steps, steps, steps, if, name, run, uses, steps

### Community 74 - "test_observability.py"
Cohesion: 0.11
Nodes (3): _clean_langsmith_cache(), TestPricingAndUsageExtraction, TestRedactionAndAnonymizer

### Community 75 - "chat.py"
Cohesion: 0.13
Nodes (4): parse_session_filter(), RagChat, run_interactive(), run_onboard()

### Community 76 - "evaluation/agent.py"
Cohesion: 0.12
Nodes (4): trace_span(), _chunk_metadata(), ChunkMetadata, PipelineRagAgent

### Community 77 - "resilience.py"
Cohesion: 0.13
Nodes (6): AsyncMeasurable, is_retryable(), measure_with_resilience(), _retry_after_seconds(), retry_delay(), _status_code_of()

### Community 78 - "_RecordingLangSmithClient"
Cohesion: 0.14
Nodes (3): _RecordingLangSmithClient, _StubStreamingLLM, TestTracingHierarchyAndFeedback

### Community 79 - "collections_abc"
Cohesion: 0.06
Nodes (14): APIKeyMissingError, AppError, ConfigError, ProviderError, McpToolError, build_provider_adapter(), _get_nested_attribute(), build_provider() (+6 more)

### Community 80 - "sanitize_payload"
Cohesion: 0.19
Nodes (7): build_langsmith_anonymizer(), _anonymize(), _is_luhn_valid(), _is_sensitive_key(), _redact_card_match(), redact_text(), sanitize_payload()

### Community 81 - ".__init__"
Cohesion: 0.14
Nodes (3): _FastMcpSession, McpClient, McpSession

### Community 84 - "settings.py"
Cohesion: 0.09
Nodes (5): _Base, _env_file_mtime(), _is_local_url(), BaseMetadataFilterBuilder, make_settings()

### Community 85 - "deep_evals_matric/bootstrap.py"
Cohesion: 0.16
Nodes (7): _build_component(), build_default_agent(), _import_app_module(), _load_settings(), _reject_fake_llm(), _setting_text(), EvalConfigError

### Community 86 - "live-observability-smoke"
Cohesion: 0.29
Nodes (7): live-observability-smoke, environment, if, name, needs, runs-on, timeout-minutes

### Community 87 - "sys"
Cohesion: 0.16
Nodes (4): main(), test_gemini_chat(), _get_embedding(), main()

### Community 88 - "test"
Cohesion: 0.24
Nodes (7): APP_ENV, LANGSMITH_TRACING, test, env, name, runs-on, timeout-minutes

### Community 89 - "deep_evals_matric/evaluation/__init__.py"
Cohesion: 0.17
Nodes (7): EvalStage, GeneratorStage, RateLimiter, RetryPolicy, RetrievalStage, build_stages(), SecurityStage

### Community 102 - "LangSmith Observability & Monitoring Guide"
Cohesion: 0.22
Nodes (8): 1. Configuration, 3. Using the Observability Helpers in Application Code, 4. Monitoring Cost Spikes, Latency, Error Rates & Alerting in LangSmith, 5. Verification Checklist, LangSmith Observability & Monitoring Guide, Propagate Dynamic Tags, Metadata & Multi-Turn Threads, Recommended LangSmith Alerts & Automation Rules, Secret & PII Redaction

### Community 103 - "trace_scope"
Cohesion: 0.16
Nodes (3): 2. Coverage of All 20 LangSmith Observability Data Points, trace_scope(), TraceContext

### Community 104 - "app.js"
Cohesion: 0.20
Nodes (18): apiJson(), appendErrorMessage(), appendUserMessage(), bootstrap(), clearEmptyState(), createFeedbackControls(), dropzone, el() (+10 more)

### Community 105 - "uuid"
Cohesion: 0.20
Nodes (5): _LocalRecorderClient, main(), _run_live(), _run_offline(), _run_traced_workflow()

### Community 106 - "asyncio"
Cohesion: 0.17
Nodes (8): main(), _interactive(), main(), _one_shot(), _print_answer(), human_size(), list_staged(), main()

### Community 107 - "environment"
Cohesion: 0.33
Nodes (6): default, description, options, required, type, environment

### Community 108 - "on"
Cohesion: 0.33
Nodes (6): on, pull_request, push, workflow_dispatch, branches, branches

### Community 109 - "routes.py"
Cohesion: 0.10
Nodes (7): create_app(), handle_app_error(), handle_filter_error(), _default_frontend_dir(), run_server(), error_response_for(), get_service()

### Community 112 - "build_generator_metric_factories"
Cohesion: 0.14
Nodes (4): build_generator_metric_factories(), make_correctness_geval(), make_pii_leakage_geval(), make_prompt_injection_geval()

### Community 113 - "docker"
Cohesion: 0.40
Nodes (5): name, needs, runs-on, timeout-minutes, docker

### Community 115 - "ingest_demo.py"
Cohesion: 0.32
Nodes (6): build_csv(), build_docx(), build_html(), build_pdf(), main(), run()

### Community 116 - "hygiene"
Cohesion: 0.50
Nodes (4): name, runs-on, timeout-minutes, hygiene

### Community 117 - "ConcreteEmbedModel"
Cohesion: 0.08
Nodes (5): ConcreteEmbedModel, secret(), TestBaseLangChainEmbed, _generate_embedding_sync(), _generate_embedding_sync()

## Knowledge Gaps
- **26 isolated node(s):** `project6-1`, `FastAPI & AWS Cloud Services`, `LangGraph & Model Context Protocol (MCP)`, `LangSmith Tracing & Observability`, `Machine Learning & NLP Data Pipelines` (+21 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1119 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **39 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `AppSettings` connect `AppSettings` to `Metadata Filter Builder`, `.ask`, `Ingestion Loaders & Factory`, `RecursiveSplitter`, `MCP Agent Unit Tests`, `Query Summarizer & Tests`, `ingestion/upload.py`, `Root MCP Agent Tests`, `services.py`, `Provider Failure Tests`, `observability/__init__.py`, `Message`, `qdrant_store.py`, `test_ingestion_service.py`, `mcp_github/agent.py`, `IngestionService`, `AppSettings`, `get_settings`, `Semantic Cache Unit Tests`, `.__init__`, `RerankRequest`, `Redis Cache Ping & Clear`, `pathlib`, `_make_test_client`, `Ingestion Pipeline Integration Tests`, `SpanHandle`, `langsmith.py`, `QdrantVectorStore`, `pdf_loader.py`, `chat.py`, `evaluation/agent.py`, `_RecordingLangSmithClient`, `collections_abc`, `settings.py`, `trace_scope`, `uuid`, `asyncio`, `routes.py`, `AppState`, `ingest_demo.py`, `ConcreteEmbedModel`, `.__init__`, `get_logger`, `build_github_agent`, `test_gemini_embed.py`, `FakeLLM`, `settings`?**
  _High betweenness centrality (0.162) - this node is a cross-community bridge._
- **Are the 80 inferred relationships involving `AppSettings` (e.g. with `RagChat` and `main()`) actually correct?**
  _`AppSettings` has 80 INFERRED edges - model-reasoned connections that need verification._
- **What connects `project6-1`, `FastAPI & AWS Cloud Services`, `LangGraph & Model Context Protocol (MCP)` to the rest of the system?**
  _26 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Evaluation Results & History` be split into smaller, more focused modules?**
  _Cohesion score 0.06713286713286713 - nodes in this community are weakly interconnected._
- **Why does `RedisSemanticCache` connect `Redis Cache Ping & Clear` to `Redis Entry Decoders`, `get_settings`, `Semantic Cache Unit Tests`, `pathlib`, `._key`, `Semantic Cache Lookup`, `AppSettings`?**
  _High betweenness centrality (0.029) - this node is a cross-community bridge._
- **Are the 13 inferred relationships involving `LLMError` (e.g. with `_create_retry_decorator()` and `with_retry()`) actually correct?**
  _`LLMError` has 13 INFERRED edges - model-reasoned connections that need verification._
- **Should `Evaluation CLI & Bootstrap` be split into smaller, more focused modules?**
  _Cohesion score 0.08383838383838384 - nodes in this community are weakly interconnected._