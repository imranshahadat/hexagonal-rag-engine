# Graph Report - llm_fabric_errors  (2026-12-04)

## Corpus Check
- 219 files · ~171,527 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 8 file(s) not represented in the graph (top: (none) 5, .env 1, .example 1)

## Summary
- 2461 nodes · 5598 edges · 124 communities (73 shown, 51 thin omitted)
- Extraction: 90% EXTRACTED · 10% INFERRED · 0% AMBIGUOUS · INFERRED: 535 edges (avg confidence: 0.92)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `50223121`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- Evaluation Results & History
- Evaluation CLI & Bootstrap
- runner.py
- Metadata Filter Builder
- Corpus & Operations Docs
- Architecture & Agent Skills
- chat.py
- .ask
- Hexagonal Architecture Specs
- metrics.py
- Ingestion Loaders & Factory
- test_ingestion_splitter.py
- Docker Compose Services
- MCP Agent Unit Tests
- Query Summarizer & Tests
- build_llm
- Evaluation Pipeline & Aggregation
- Text & CSV Loaders
- ingestion/upload.py
- Root MCP Agent Tests
- Provider Failure Tests
- observability/__init__.py
- LLMError
- qdrant_store.py
- test_ingestion_service.py
- typing
- RAG Requirements & Resume
- mcp_github/guard.py
- with
- TestSettingsLangSmithConfig
- build_embed
- UN Afghanistan Report (S/2026/728)
- IngestionService
- Tenacity Retry Logic
- AppSettings
- get_settings
- Vector Store Port Contracts
- Semantic Cache Unit Tests
- cd.yml
- _StubOpenAIEmbeddings
- with
- pdf_loader.py
- run_startup_health_checks
- RerankRequest
- Redis Cache Ping & Clear
- ci.yml
- .evaluate_case
- Evaluation Dataset Loaders
- EchoSummaryLLM
- test_reranker.py
- Ingestion Pipeline Integration Tests
- reranker/factory.py
- MCP Client Test Doubles
- SpanHandle
- run_live_smoke
- BaseLangChainReranker
- FakeEmbed
- Semantic Cache Lookup
- langsmith.py
- updates
- env
- publish-image
- QdrantVectorStore
- release
- steps
- HTML Content Parser
- RerankResult
- steps
- DOCX Document Loader
- TestPricingAndUsageExtraction
- FakeGeminiModel
- evaluation/agent.py
- FakeGeminiModel
- _RecordingLangSmithClient
- embed/builder.py
- sanitize_payload
- .__init__
- Unit Test Env Isolation
- Embedding Test Stubs
- settings.py
- CohereReranker
- live-observability-smoke
- build_embed
- test
- verify_reranker.py
- .astream
- Docker Helper Script
- Project Package Config
- LangSmith Observability & Monitoring Guide
- trace_scope
- _AlwaysRateLimited
- _LocalRecorderClient
- environment
- on
- _RedirectGuard
- PromptTemplateRef
- build_provider
- build_provider_adapter
- docker
- TestRedactionAndAnonymizer
- hygiene
- secret
- available_providers

## God Nodes (most connected - your core abstractions)
1. `AppSettings` - 157 edges
2. `LLMError` - 53 edges
3. `Message` - 45 edges
4. `RedisSemanticCache` - 45 edges
5. `get_settings()` - 44 edges
6. `Document` - 40 edges
7. `trace_span()` - 40 edges
8. `SourceFile` - 38 edges
9. `get_logger()` - 36 edges
10. `EmbedRequest` - 32 edges

## Surprising Connections (you probably didn't know these)
- `Secret & PII Redaction` --references--> `trace_span()`  [INFERRED]
  docs/LANGSMITH_OBSERVABILITY.md → src/project6_1/core/observability/langsmith.py
- `Recommended LangSmith Monitoring Dashboards` --references--> `VectorStoreError`  [INFERRED]
  docs/LANGSMITH_OBSERVABILITY.md → src/project6_1/core/exceptions/vector_store.py
- `Recommended LangSmith Monitoring Dashboards` --references--> `LLMRateLimitError`  [INFERRED]
  docs/LANGSMITH_OBSERVABILITY.md → src/project6_1/core/exceptions/llm.py
- `Recommended LangSmith Monitoring Dashboards` --references--> `IndexingError`  [INFERRED]
  docs/LANGSMITH_OBSERVABILITY.md → src/project6_1/core/exceptions/ingestion.py
- `2. Coverage of All 20 LangSmith Observability Data Points` --references--> `PipelineRagAgent`  [INFERRED]
  docs/LANGSMITH_OBSERVABILITY.md → src/project6_1/evaluation/agent.py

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

## Communities (124 total, 51 thin omitted)

### Community 0 - "Evaluation Results & History"
Cohesion: 0.06
Nodes (32): _agent_label(), append_run_history(), _backup_history(), build_history_entry(), _discard_lock(), _extract_runs(), _get_int(), _get_number() (+24 more)

### Community 1 - "Evaluation CLI & Bootstrap"
Cohesion: 0.06
Nodes (22): _build_component(), build_default_agent(), _import_app_module(), _load_settings(), _reject_fake_llm(), _setting_text(), _build_agent(), _build_parser() (+14 more)

### Community 2 - "runner.py"
Cohesion: 0.06
Nodes (24): apply_thresholds(), AsyncMeasurable, EvalStage, make_llm_test_case(), merge_results(), MetricRunResult, passes_threshold(), GeneratorStage (+16 more)

### Community 3 - "Metadata Filter Builder"
Cohesion: 0.06
Nodes (7): QdrantFilterBuilder, BaseMetadataFilterBuilder, MetadataFilterError, parse_filter_conditions(), make_settings(), TestParseFilterConditions, TestQdrantFilterBuilder

### Community 4 - "Corpus & Operations Docs"
Cohesion: 0.06
Nodes (48): afghanistan_caac_s_2026_728_eval.json (Full RAG Benchmark), Curated Evaluation Datasets (golden_dataset/), Golden_Retriver.json (Retrieval-Only Benchmark), Imran.pdf (Resume / CV Corpus Document), n2622546.pdf (UN Security Council Report S/2026/728), RAG Application Requirements Clarification Worksheet.pdf, Source Corpus Documents (mydoc/), deep_evals_matric Production Evaluation Harness Delivery Notes (+40 more)

### Community 5 - "Architecture & Agent Skills"
Cohesion: 0.07
Nodes (28): Master Skill Router (llm-fabric-errors), LLM, Embedding & Reranker Providers Skill (llm-providers), LLM Provider Adapter Known Gotchas, Multi-Provider Adapter Extension Checklist, Guarded GitHub MCP Q&A Agent & Text Security Guards Skill (mcp-github-agent), RAG Text Security Guards (core/security/guard.py), RAG Eval Harness Extension Checklists, Modular RAG Evaluation Harness Skill (rag-evals) (+20 more)

### Community 6 - "chat.py"
Cohesion: 0.06
Nodes (16): parse_session_filter(), RagChat, run_interactive(), run_onboard(), InjectionScan, redact_secrets(), sanitize_chunks(), scan_injection() (+8 more)

### Community 7 - ".ask"
Cohesion: 0.07
Nodes (11): AgentAnswer, args_policy_gate(), Audit, Budget, count_input_tokens(), GeminiModel, GeminiSdkModel, GitHubQAAgent (+3 more)

### Community 8 - "Hexagonal Architecture Specs"
Cohesion: 0.08
Nodes (34): src/ Application Source Root, main() Startup Health Entry Point, project6_1 Application Package, Core Cross-Cutting Layer (core/), AppSettings Configuration Model, LLMProviderEnum, DI Composition Root (providers.py), run_startup_health_checks() (+26 more)

### Community 9 - "metrics.py"
Cohesion: 0.07
Nodes (7): build_generator_metric_factories(), build_retrieval_metric_factories(), build_security_metric_factories(), make_correctness_geval(), make_pii_leakage_geval(), make_prompt_injection_geval(), build_judge_metric_factories()

### Community 10 - "Ingestion Loaders & Factory"
Cohesion: 0.07
Nodes (9): available_loaders(), build_loader(), build_splitter(), RecursiveSplitter, BaseLoader, BaseSplitter, Chunk, IngestionResult (+1 more)

### Community 11 - "test_ingestion_splitter.py"
Cohesion: 0.09
Nodes (19): build_csv(), build_docx(), build_html(), build_pdf(), main(), run(), human_size(), list_staged() (+11 more)

### Community 12 - "Docker Compose Services"
Cohesion: 0.05
Nodes (40): build, depends_on, env_file, environment, volumes, qdrant, redis, path (+32 more)

### Community 13 - "MCP Agent Unit Tests"
Cohesion: 0.19
Nodes (19): LoopLimits, FakeUsage, _function_response_of(), make_agent(), make_settings(), make_tools(), test_allowlist_hides_unlisted_tools(), test_args_gate_blocks_foreign_account() (+11 more)

### Community 14 - "Query Summarizer & Tests"
Cohesion: 0.09
Nodes (8): LLMQuerySummarizer, BaseQuerySummarizer, SummarizedQuery, make_settings(), StubLLM, test_settings_defaults(), test_settings_env_overrides(), TestSummarize

### Community 15 - "build_llm"
Cohesion: 0.19
Nodes (6): main(), _verify_chat(), _verify_embed(), build_provider(), _resolve_attr(), build_llm()

### Community 16 - "Evaluation Pipeline & Aggregation"
Cohesion: 0.08
Nodes (22): RagAgentProtocol, aggregate_results(), _apply_mode_override(), _build_final_record(), _evaluate_one(), _iso(), _judge_model_name(), PipelineOptions (+14 more)

### Community 18 - "Text & CSV Loaders"
Cohesion: 0.09
Nodes (10): DocumentLoadError, PdfLoader, CsvLoader, _decode(), HtmlLoader, JsonLoader, TextLoader, _TextLoaderBase (+2 more)

### Community 19 - "ingestion/upload.py"
Cohesion: 0.10
Nodes (16): FileTooLargeError, IndexingError, IngestionError, UnsupportedFileTypeError, UploadStagingError, sanitize_filename(), suffix_of(), _check_magic_bytes() (+8 more)

### Community 20 - "Root MCP Agent Tests"
Cohesion: 0.19
Nodes (18): FakeUsage, _function_response_of(), make_agent(), make_settings(), make_tools(), test_allowlist_hides_unlisted_tools(), test_args_gate_blocks_foreign_account(), test_args_gate_blocks_foreign_owner_argument() (+10 more)

### Community 22 - "Provider Failure Tests"
Cohesion: 0.16
Nodes (15): LLMProviderEnum, make_settings(), test_chat_only_provider_rejected_for_embeddings(), test_dev_env_allows_localhost_defaults(), test_embed_without_api_key_raises_api_key_missing(), test_fake_llm_needs_no_key_and_echoes(), test_llm_registry_covers_every_enum_value(), test_llm_without_api_key_raises_api_key_missing() (+7 more)

### Community 23 - "observability/__init__.py"
Cohesion: 0.11
Nodes (15): Files & Symbols, `src/project6_1/core/observability/` — LangSmith Tracing & Observability, current_run_id(), flush_traces(), reset_langsmith_client(), _as_int(), compute_usage(), estimate_cost_usd() (+7 more)

### Community 24 - "LLMError"
Cohesion: 0.04
Nodes (34): APIKeyMissingError, AppError, ConfigError, ProviderError, LLMAuthError, LLMConnectionError, LLMContextLengthError, LLMError (+26 more)

### Community 25 - "qdrant_store.py"
Cohesion: 0.14
Nodes (5): EmbeddingDimensionMismatchError, VectorStoreError, VectorStoreProviderError, available_vector_store_providers(), BaseVectorStore

### Community 26 - "test_ingestion_service.py"
Cohesion: 0.16
Nodes (21): stage_upload(), FakeEmbed, make_settings(), test_build_loader_rejects_unknown(), test_build_splitter_returns_configured_splitter(), test_ingest_and_index_embeds_and_upserts(), test_ingest_and_index_without_chunks_is_noop(), test_service_ingests_bytes_end_to_end() (+13 more)

### Community 27 - "typing"
Cohesion: 0.04
Nodes (31): main(), test_gemini_chat(), main(), _install_stub(), _interactive(), main(), _one_shot(), _print_answer() (+23 more)

### Community 28 - "RAG Requirements & Resume"
Cohesion: 0.09
Nodes (24): Agentic Coding & API Infrastructure, AI Guardrails & Pydantic Structured Outputs, Enterprise Agentic RAG & LLMOps Platform, FastAPI & AWS Cloud Services, Imran Ali, LangGraph & Model Context Protocol (MCP), LangSmith Tracing & Observability, Systematic LLM Evaluation (RAG & Hallucination Metrics) (+16 more)

### Community 29 - "mcp_github/guard.py"
Cohesion: 0.25
Nodes (3): InjectionScan, sanitize_chunks(), scan_injection()

### Community 30 - "with"
Cohesion: 0.12
Nodes (17): with, body, cache-dependency-glob, cache-from, cache-to, context, enable-cache, files (+9 more)

### Community 32 - "build_embed"
Cohesion: 0.14
Nodes (5): CachedEmbed, BaseEmbed, CountingEmbed, test_cached_embed_evicts_least_recently_used(), test_cached_embed_skips_repeated_text()

### Community 33 - "UN Afghanistan Report (S/2026/728)"
Cohesion: 0.17
Nodes (23): Deprivation of Liberty & Juvenile Justice Gap, Convention on the Rights of the Child (CRC) & Optional Protocol, Country Task Force on Monitoring and Reporting (UNAMA & UNICEF), International Explosive Ordnance & Mine Clearance Treaties, Hizb-i Islami Gulbuddin, Islamic State in Iraq and the Levant-Khorasan (ISIL-K), Law on the Propagation of Virtue and the Prevention of Vice (21 August 2024), Afghanistan Multidimensional Humanitarian & Returnee Crisis (+15 more)

### Community 35 - "Tenacity Retry Logic"
Cohesion: 0.14
Nodes (9): _create_retry_decorator(), with_retry(), test_retry_exhausts_attempts_and_reraises(), always_fails(), test_retry_skips_non_retryable_errors(), test_retry_succeeds_after_connection_error(), call_llm(), test_retry_succeeds_after_rate_limit() (+1 more)

### Community 36 - "AppSettings"
Cohesion: 0.04
Nodes (13): AppSettings, BaseLangChainEmbed, CohereEmbeddingModel, available_embed_providers(), GeminiEmbeddingModel, OpenRouterEmbeddingModel, VercelEmbeddingModel, EmbedRequest (+5 more)

### Community 37 - "get_settings"
Cohesion: 0.05
Nodes (13): FakeLLM, reset_settings_cache(), get_llm(), get_query_summarizer(), get_semantic_cache(), reset_llm_cache(), reset_summarizer_cache(), get_logger() (+5 more)

### Community 38 - "Vector Store Port Contracts"
Cohesion: 0.13
Nodes (6): run_offline(), SearchQuery, SearchResult, VectorDocument, MemoryVectorStore, FakeVectorStore

### Community 39 - "Semantic Cache Unit Tests"
Cohesion: 0.14
Nodes (4): cache(), make_settings(), TestFailureHandling, TestStore

### Community 40 - "cd.yml"
Cohesion: 0.15
Nodes (12): concurrency, cancel-in-progress, group, env, IMAGE_NAME, REGISTRY, jobs, verify (+4 more)

### Community 42 - "with"
Cohesion: 0.15
Nodes (13): with, cache-dependency-glob, cache-from, cache-to, context, enable-cache, load, name (+5 more)

### Community 43 - "pdf_loader.py"
Cohesion: 0.16
Nodes (4): _inside_any_table(), _pad(), document_id(), file_fingerprint()

### Community 44 - "run_startup_health_checks"
Cohesion: 0.16
Nodes (6): run_startup_health_checks(), configure_logging(), redact_sensitive(), main(), test_secret_shaped_values_in_messages_are_redacted(), test_sensitive_keys_are_redacted()

### Community 46 - "RerankRequest"
Cohesion: 0.18
Nodes (6): RerankRequest, _FakeReranker, test_rerank_handles_top_k_larger_than_documents(), test_rerank_honours_adapter_ordering(), test_rerank_returns_at_most_top_k(), test_rerank_uses_settings_top_k_when_none_passed()

### Community 47 - "Redis Cache Ping & Clear"
Cohesion: 0.20
Nodes (3): RedisSemanticCache, TestClearAndPing, TestLookup

### Community 48 - "ci.yml"
Cohesion: 0.17
Nodes (11): concurrency, cancel-in-progress, group, jobs, quality, name, permissions, contents (+3 more)

### Community 50 - "Evaluation Dataset Loaders"
Cohesion: 0.13
Nodes (12): _guess_category(), Dataset, DatasetError, load_dataset(), load_dataset_from_source(), _load_eval_samples(), _load_test_cases(), MetricCategory (+4 more)

### Community 52 - "test_reranker.py"
Cohesion: 0.20
Nodes (5): failing_reranker(), fake_reranker(), fake_settings(), test_rerank_request_shape(), test_rerank_result_shape()

### Community 53 - "Ingestion Pipeline Integration Tests"
Cohesion: 0.18
Nodes (9): HashEmbed, make_service(), paragraph(), settings(), test_chunk_metadata_flows_into_search_results(), test_index_failure_rolls_back_upserted_batches(), test_ingest_batch_size_settings_are_honored(), test_rollback_failure_does_not_mask_original_error() (+1 more)

### Community 54 - "reranker/factory.py"
Cohesion: 0.19
Nodes (3): available_rerankers(), BaseReranker, test_cohere_is_registered_by_default()

### Community 56 - "MCP Client Test Doubles"
Cohesion: 0.19
Nodes (5): McpTool, FakeMcpClient, FakeSession, FakeMcpClient, FakeSession

### Community 58 - "run_live_smoke"
Cohesion: 0.18
Nodes (11): run_live_smoke, on, push, workflow_dispatch, branches, tags, default, description (+3 more)

### Community 62 - "langsmith.py"
Cohesion: 0.10
Nodes (10): _config_fingerprint(), configure_langsmith(), _extract_prompt_text(), get_langsmith_client(), _hash_prompt(), _on_tracing_error(), record_batch_eval_feedback(), record_feedback() (+2 more)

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

### Community 72 - "steps"
Cohesion: 0.46
Nodes (8): steps, steps, steps, if, name, run, uses, steps

### Community 73 - "DOCX Document Loader"
Cohesion: 0.20
Nodes (3): DocxLoader, flush(), rows_to_markdown()

### Community 75 - "FakeGeminiModel"
Cohesion: 0.12
Nodes (4): FakeCandidate, FakeCount, FakeGeminiModel, FakeResponse

### Community 76 - "evaluation/agent.py"
Cohesion: 0.11
Nodes (6): _index_chunks(), build_vector_store(), _chunk_metadata(), ChunkMetadata, PipelineRagAgent, build_pipeline_agent()

### Community 77 - "FakeGeminiModel"
Cohesion: 0.14
Nodes (4): FakeCandidate, FakeCount, FakeGeminiModel, FakeResponse

### Community 80 - "sanitize_payload"
Cohesion: 0.19
Nodes (7): build_langsmith_anonymizer(), _anonymize(), _is_luhn_valid(), _is_sensitive_key(), _redact_card_match(), redact_text(), sanitize_payload()

### Community 81 - ".__init__"
Cohesion: 0.14
Nodes (3): _FastMcpSession, McpClient, McpSession

### Community 84 - "settings.py"
Cohesion: 0.07
Nodes (5): _Base, _env_file_mtime(), _is_local_url(), secret(), unit()

### Community 86 - "live-observability-smoke"
Cohesion: 0.29
Nodes (7): live-observability-smoke, environment, if, name, needs, runs-on, timeout-minutes

### Community 87 - "build_embed"
Cohesion: 0.14
Nodes (8): check(), run_live(), LLMProviderError, build_embed(), build_reranker(), test_build_reranker_raises_on_unknown_provider(), _get_embedding(), main()

### Community 88 - "test"
Cohesion: 0.24
Nodes (7): APP_ENV, LANGSMITH_TRACING, test, env, name, runs-on, timeout-minutes

### Community 90 - ".astream"
Cohesion: 0.17
Nodes (3): suppress_langchain_tracing(), _run_without_duplicate_trace(), _call_with_retry()

### Community 102 - "LangSmith Observability & Monitoring Guide"
Cohesion: 0.20
Nodes (9): 1. Configuration, 3. Using the Observability Helpers in Application Code, 4. Monitoring Cost Spikes, Latency, Error Rates & Alerting in LangSmith, 5. Verification Checklist, LangSmith Observability & Monitoring Guide, Propagate Dynamic Tags, Metadata & Multi-Turn Threads, Recommended LangSmith Alerts & Automation Rules, Recommended LangSmith Monitoring Dashboards (+1 more)

### Community 103 - "trace_scope"
Cohesion: 0.16
Nodes (3): 2. Coverage of All 20 LangSmith Observability Data Points, trace_scope(), TraceContext

### Community 107 - "environment"
Cohesion: 0.33
Nodes (6): default, description, options, required, type, environment

### Community 108 - "on"
Cohesion: 0.33
Nodes (6): on, pull_request, push, workflow_dispatch, branches, branches

### Community 113 - "docker"
Cohesion: 0.40
Nodes (5): name, needs, runs-on, timeout-minutes, docker

### Community 116 - "hygiene"
Cohesion: 0.50
Nodes (4): name, runs-on, timeout-minutes, hygiene

## Knowledge Gaps
- **26 isolated node(s):** `project6-1`, `FastAPI & AWS Cloud Services`, `LangGraph & Model Context Protocol (MCP)`, `LangSmith Tracing & Observability`, `Machine Learning & NLP Data Pipelines` (+21 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1048 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **51 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `AppSettings` connect `AppSettings` to `Metadata Filter Builder`, `chat.py`, `.ask`, `Ingestion Loaders & Factory`, `test_ingestion_splitter.py`, `MCP Agent Unit Tests`, `Query Summarizer & Tests`, `build_llm`, `Text & CSV Loaders`, `ingestion/upload.py`, `Root MCP Agent Tests`, `Provider Failure Tests`, `LLMError`, `qdrant_store.py`, `test_ingestion_service.py`, `typing`, `TestSettingsLangSmithConfig`, `IngestionService`, `Tenacity Retry Logic`, `get_settings`, `Vector Store Port Contracts`, `Semantic Cache Unit Tests`, `pdf_loader.py`, `run_startup_health_checks`, `.__init__`, `Redis Cache Ping & Clear`, `test_reranker.py`, `Ingestion Pipeline Integration Tests`, `reranker/factory.py`, `SpanHandle`, `BaseLangChainReranker`, `langsmith.py`, `QdrantVectorStore`, `evaluation/agent.py`, `_RecordingLangSmithClient`, `embed/builder.py`, `settings.py`, `CohereReranker`, `build_embed`, `trace_scope`, `build_provider_adapter`?**
  _High betweenness centrality (0.209) - this node is a cross-community bridge._
- **Are the 77 inferred relationships involving `AppSettings` (e.g. with `RagChat` and `main()`) actually correct?**
  _`AppSettings` has 77 INFERRED edges - model-reasoned connections that need verification._
- **What connects `project6-1`, `FastAPI & AWS Cloud Services`, `LangGraph & Model Context Protocol (MCP)` to the rest of the system?**
  _26 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Evaluation Results & History` be split into smaller, more focused modules?**
  _Cohesion score 0.06436487638533675 - nodes in this community are weakly interconnected._
- **Why does `Message` connect `LLMError` to `get_settings`, `Vector Store Port Contracts`, `chat.py`, `evaluation/agent.py`, `Query Summarizer & Tests`, `EchoSummaryLLM`, `observability/__init__.py`, `.astream`?**
  _High betweenness centrality (0.036) - this node is a cross-community bridge._
- **Are the 13 inferred relationships involving `LLMError` (e.g. with `_create_retry_decorator()` and `with_retry()`) actually correct?**
  _`LLMError` has 13 INFERRED edges - model-reasoned connections that need verification._
- **Should `Evaluation CLI & Bootstrap` be split into smaller, more focused modules?**
  _Cohesion score 0.06128364389233954 - nodes in this community are weakly interconnected._