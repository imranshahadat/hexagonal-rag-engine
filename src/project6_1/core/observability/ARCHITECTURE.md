# `src/project6_1/core/observability/` — LangSmith Tracing & Observability

Project-level LangSmith tracing, cost/token accounting, PII/secret redaction, prompt versioning, and feedback APIs.

## Files & Symbols

| File | Responsibility | Key Symbols |
| :--- | :--- | :--- |
| `langsmith.py` | LangSmith client lifecycle, nested spans, thread/session propagation, Prompt Hub resolution, and human/automated feedback | `configure_langsmith`, `get_langsmith_client`, `reset_langsmith_client`, `flush_traces`, `current_run_id`, `TraceContext`, `trace_scope`, `trace_span`, `SpanHandle`, `PromptTemplateRef`, `resolve_prompt_template`, `record_feedback`, `record_batch_eval_feedback` |
| `pricing.py` | Model pricing table, gateway prefix normalization, LangChain/Gemini usage extraction, and USD cost calculation | `ModelPricing`, `MODEL_PRICING_USD`, `TokenUsage`, `normalize_model_name`, `lookup_pricing`, `estimate_cost_usd`, `compute_usage`, `estimate_text_tokens`, `extract_langchain_usage`, `extract_gemini_usage` |
| `redaction.py` | Recursive secret + optional PII scrubbing for span payloads and `langsmith.Client(anonymizer=...)` | `redact_text`, `sanitize_payload`, `build_langsmith_anonymizer` |
| `__init__.py` | Public facade re-exporting all observability helpers | `__all__` |
