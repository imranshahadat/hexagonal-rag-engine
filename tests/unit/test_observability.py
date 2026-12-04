"""Unit tests for LangSmith observability, pricing, redaction, and tracing helpers.

Runs 100% offline with zero network calls: uses an in-memory stub LangSmith
Client to capture ``create_run`` / ``update_run`` / ``create_feedback`` calls
and verifies parent-child trees, tokens, USD costs, TTFT, redaction, and errors.
"""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, cast

import pytest
from langsmith import Client
from pydantic import SecretStr

from project6_1.core.config.settings import REDACTION_PLACEHOLDER, AppSettings
from project6_1.core.observability import (
    PromptTemplateRef,
    build_langsmith_anonymizer,
    compute_usage,
    configure_langsmith,
    estimate_cost_usd,
    extract_gemini_usage,
    extract_langchain_usage,
    normalize_model_name,
    record_batch_eval_feedback,
    record_feedback,
    redact_text,
    reset_langsmith_client,
    resolve_prompt_template,
    sanitize_payload,
    trace_scope,
    trace_span,
)
from project6_1.domains.infrastructure.llm.base import BaseLangChainLLM
from project6_1.domains.interfaces.llm.base import Message


class _RecordingLangSmithClient:
    """Offline stub mimicking the langsmith.Client tracing & feedback surface."""

    def __init__(self) -> None:
        self.created_runs: list[dict[str, Any]] = []
        self.updated_runs: list[dict[str, Any]] = []
        self.feedbacks: list[dict[str, Any]] = []
        self.pulled_prompts: dict[str, Any] = {}

    def create_run(self, **kwargs: Any) -> None:
        self.created_runs.append(dict(kwargs))

    def update_run(self, run_id: Any, **kwargs: Any) -> None:
        self.updated_runs.append({"id": str(run_id), **kwargs})

    def create_feedback(self, **kwargs: Any) -> Any:
        self.feedbacks.append(dict(kwargs))
        return SimpleNamespace(id="fb-1")

    def pull_prompt(self, identifier: str) -> Any:
        if identifier not in self.pulled_prompts:
            raise KeyError(identifier)
        return self.pulled_prompts[identifier]

    def flush(self) -> None:
        return None


class _StubStreamingLLM(BaseLangChainLLM):
    """Concrete BaseLangChainLLM test double supporting both sync & streaming."""

    PROVIDER = "openai"
    DEFAULT_MODEL = "gpt-4o-mini"

    def _get_configured_model_name(self) -> str:
        return self._settings.llm_model or self.DEFAULT_MODEL

    def _generate(self, messages: list[Message]) -> str:
        fake_response = SimpleNamespace(
            content="grounded answer",
            usage_metadata={
                "input_tokens": 120,
                "output_tokens": 40,
                "total_tokens": 160,
                "input_token_details": {"cache_read": 20},
                "output_token_details": {"reasoning": 10},
            },
        )
        self._record_response_usage(fake_response)
        return "grounded answer"

    def _stream_sync(self, messages: list[Message]) -> Iterator[str]:
        yield "Hello "
        yield "world"
        self._record_response_usage(
            SimpleNamespace(
                usage_metadata={
                    "input_tokens": 50,
                    "output_tokens": 10,
                    "total_tokens": 60,
                }
            )
        )


@pytest.fixture(autouse=True)
def _clean_langsmith_cache() -> Iterator[None]:
    reset_langsmith_client()
    yield
    reset_langsmith_client()


class TestSettingsLangSmithConfig:
    """AppSettings supports both canonical LANGSMITH_* and legacy LANGCHAIN_* aliases."""

    def test_disabled_by_default(self) -> None:
        settings = AppSettings()
        assert settings.langsmith_tracing is False
        assert settings.langsmith_enabled is False
        assert settings.langsmith_project == "project6-1-rag"
        assert settings.langsmith_redact_pii is True
        assert configure_langsmith(settings) is None

    def test_accepts_legacy_langchain_env_aliases(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
        monkeypatch.setenv("LANGCHAIN_API_KEY", "lsv2_pt_testkey1234567890abcdef")
        monkeypatch.setenv("LANGCHAIN_PROJECT", "legacy-rag-project")
        monkeypatch.setenv("LANGCHAIN_ENDPOINT", "https://eu.api.smith.langchain.com")
        monkeypatch.setenv("LANGSMITH_DEFAULT_TAGS", "team:ai, feature:hybrid")

        settings = AppSettings()
        assert settings.langsmith_tracing is True
        assert settings.langsmith_enabled is True
        assert settings.langsmith_project == "legacy-rag-project"
        assert settings.langsmith_endpoint == "https://eu.api.smith.langchain.com"
        assert settings.langsmith_tags == ("team:ai", "feature:hybrid")

    def test_api_key_is_redacted_in_model_dump(self) -> None:
        settings = AppSettings(
            langsmith_tracing=True,
            langsmith_api_key=SecretStr("lsv2_pt_secret_value_1234567890"),
        )
        dumped = settings.model_dump()
        assert dumped["langsmith_api_key"] == REDACTION_PLACEHOLDER


class TestPricingAndUsageExtraction:
    """Token normalization, cached/reasoning breakdowns, and USD cost calculation."""

    def test_normalize_strips_gateway_prefix_and_route_tag(self) -> None:
        assert normalize_model_name("openai/gpt-4o-mini") == "gpt-4o-mini"
        assert normalize_model_name("google/gemini-2.5-flash:free") == "gemini-2.5-flash"

    def test_cached_input_discount_applied_to_cost(self) -> None:
        in_cost, out_cost, total_cost = estimate_cost_usd(
            "openai/gpt-4o-mini",
            input_tokens=1_000_000,
            output_tokens=1_000_000,
            cached_input_tokens=500_000,
        )
        # 500k uncached @ $0.15/1M ($0.075) + 500k cached @ $0.075/1M ($0.0375) = $0.1125
        assert in_cost == pytest.approx(0.1125)
        assert out_cost == pytest.approx(0.60)
        assert total_cost == pytest.approx(0.7125)

    def test_extract_langchain_usage_includes_cache_and_reasoning(self) -> None:
        response = SimpleNamespace(
            usage_metadata={
                "input_tokens": 1000,
                "output_tokens": 200,
                "total_tokens": 1200,
                "input_token_details": {"cache_read": 400},
                "output_token_details": {"reasoning": 80},
            }
        )
        usage = extract_langchain_usage(response, model="gpt-4o-mini")
        assert usage is not None
        ls_meta = usage.to_langsmith_usage_metadata()
        assert ls_meta["input_tokens"] == 1000
        assert ls_meta["output_tokens"] == 200
        assert ls_meta["total_tokens"] == 1200
        assert ls_meta["input_token_details"] == {"cache_read": 400}
        assert ls_meta["output_token_details"] == {"reasoning": 80}
        assert ls_meta["total_cost"] > 0

    def test_extract_gemini_usage_handles_cached_and_thoughts(self) -> None:
        response = SimpleNamespace(
            usage_metadata=SimpleNamespace(
                prompt_token_count=500,
                candidates_token_count=150,
                total_token_count=650,
                cached_content_token_count=100,
                thoughts_token_count=40,
            )
        )
        usage = extract_gemini_usage(response, model="gemini-2.5-flash")
        assert usage.input_tokens == 500
        assert usage.output_tokens == 150
        assert usage.cached_input_tokens == 100
        assert usage.reasoning_tokens == 40
        assert usage.total_cost_usd is not None and usage.total_cost_usd > 0


class TestRedactionAndAnonymizer:
    """Secret and PII scrubbing preserves telemetry keys while hiding sensitive data."""

    def test_redacts_secrets_and_pii_but_keeps_safe_token_metrics(self) -> None:
        payload = {
            "prompt": "Contact alice@example.com or 555-123-4567 SSN 123-45-6789",
            "api_key": "sk-proj-verysecret1234567890",
            "langsmith_key": "lsv2_pt_abcdefghijklmnop1234",
            "input_tokens": 250,
            "output_tokens": 75,
            "max_tokens": 1000,
        }
        cleaned = sanitize_payload(payload, redact_pii=True)
        assert "[REDACTED_EMAIL]" in cleaned["prompt"]
        assert "[REDACTED_PHONE]" in cleaned["prompt"]
        assert "[REDACTED_SSN]" in cleaned["prompt"]
        assert cleaned["api_key"] == "[REDACTED]"
        assert cleaned["langsmith_key"] == "[REDACTED]"
        assert cleaned["input_tokens"] == 250
        assert cleaned["output_tokens"] == 75
        assert cleaned["max_tokens"] == 1000

    def test_redact_pii_false_still_scrubs_secrets(self) -> None:
        text = "Email alice@example.com with key lsv2_pt_abcdefghijklmnop1234"
        cleaned = redact_text(text, redact_pii=False)
        assert "alice@example.com" in cleaned
        assert "lsv2_pt_" not in cleaned

    def test_anonymizer_callable_scrubs_nested_dicts(self) -> None:
        anonymizer = build_langsmith_anonymizer(redact_pii=True)
        out = anonymizer({"nested": {"user_email": "bob@corp.io", "authorization": "Bearer xyz"}})
        assert out["nested"]["user_email"] == "[REDACTED_EMAIL]"
        assert out["nested"]["authorization"] == "[REDACTED]"


class TestTracingHierarchyAndFeedback:
    """End-to-end nested RunTree, TTFT, retriever docs, errors, prompts, and feedback."""

    async def test_nested_rag_span_hierarchy_and_thread_metadata(self) -> None:
        recorder = _RecordingLangSmithClient()
        ls_client = cast("Client", recorder)
        settings = AppSettings(
            app_env="staging",
            app_version="1.2.3",
            llm_model="gpt-4o-mini",
            qdrant_url="https://qdrant.example.com",
            redis_url="rediss://redis.example.com:6379/0",
        )

        with trace_scope(
            thread_id="thread-abc-123",
            session_id="sess-1",
            user_id="user-42",
            experiment_group="exp-b",
            tags=("feature:hybrid",),
            settings=settings,
            client=ls_client,
            enabled=True,
        ):
            async with trace_span(
                "rag.turn",
                run_type="chain",
                inputs={"question": "What is RAG? Email me at alice@example.com"},
                settings=settings,
                client=ls_client,
            ) as root:
                root.record_state_transition("start", after={"step": 1})
                async with trace_span(
                    "retriever.qdrant",
                    run_type="retriever",
                    inputs={"top_k": 2},
                    settings=settings,
                    client=ls_client,
                ) as ret:
                    ret.record_documents(
                        [{"id": "doc-1", "score": 0.91, "text": "RAG combines retrieval + LLM."}]
                    )

                llm = _StubStreamingLLM(settings)
                answer = await llm.generate([Message(role="user", content="What is RAG?")])
                assert answer == "grounded answer"
                root.set_outputs({"answer": answer})
                assert root.run_id is not None

        assert len(recorder.created_runs) == 3
        by_name = {r["name"]: r for r in recorder.created_runs}
        root_run = by_name["rag.turn"]
        ret_run = by_name["retriever.qdrant"]
        llm_run = by_name["llm.openai.generate"]

        # Parent-child linkage & shared trace_id
        assert ret_run["parent_run_id"] == root_run["id"]
        assert llm_run["parent_run_id"] == root_run["id"]
        assert root_run["trace_id"] == ret_run["trace_id"] == llm_run["trace_id"]

        # Thread / user / env metadata & PII redaction
        root_meta = root_run["extra"]["metadata"]
        assert root_meta["thread_id"] == "thread-abc-123"
        assert root_meta["user_id"] == "user-42"
        assert root_meta["experiment_group"] == "exp-b"
        assert root_meta["environment"] == "staging"
        assert "[REDACTED_EMAIL]" in root_run["inputs"]["question"]

        # Verify updated runs captured documents & LLM token/cost usage
        updates_by_id = {u["id"]: u for u in recorder.updated_runs}
        ret_update = updates_by_id[str(ret_run["id"])]
        assert (
            ret_update["outputs"]["documents"][0]["page_content"] == "RAG combines retrieval + LLM."
        )

        llm_update = updates_by_id[str(llm_run["id"])]
        llm_meta = llm_update["extra"]["metadata"]
        assert llm_meta["ls_model_name"] == "gpt-4o-mini"
        assert llm_meta["ls_provider"] == "openai"
        assert llm_meta["usage_metadata"]["input_tokens"] == 120
        assert llm_meta["usage_metadata"]["input_token_details"] == {"cache_read": 20}
        assert llm_meta["usage_metadata"]["output_token_details"] == {"reasoning": 10}
        assert llm_meta["usage_metadata"]["total_cost"] > 0

    async def test_streaming_records_first_token_time(self) -> None:
        recorder = _RecordingLangSmithClient()
        ls_client = cast("Client", recorder)
        settings = AppSettings(llm_model="gpt-4o-mini")
        llm = _StubStreamingLLM(settings)

        with trace_scope(settings=settings, client=ls_client, enabled=True):
            chunks = [chunk async for chunk in llm.astream([Message(role="user", content="Hi")])]

        assert "".join(chunks) == "Hello world"
        assert len(recorder.updated_runs) == 1
        update = recorder.updated_runs[0]
        events: list[dict[str, Any]] = list(update.get("events") or [])
        event_names = [str(e.get("name", "")) for e in events]
        assert "new_token" in event_names
        assert "first_token_time_ms" in update["extra"]["metadata"]

    async def test_exception_records_traceback_and_propagates(self) -> None:
        recorder = _RecordingLangSmithClient()
        ls_client = cast("Client", recorder)
        settings = AppSettings()

        with pytest.raises(RuntimeError, match="boom"):
            async with trace_span(
                "failing.step",
                run_type="tool",
                inputs={"arg": 1},
                settings=settings,
                client=ls_client,
            ):
                raise RuntimeError("boom")

        assert len(recorder.updated_runs) == 1
        update = recorder.updated_runs[0]
        assert "RuntimeError" in str(update.get("error", ""))
        assert update["extra"]["metadata"]["error_type"] == "RuntimeError"
        assert "traceback" in update["extra"]["metadata"]

    def test_prompt_template_local_and_hub_resolution(self) -> None:
        settings = AppSettings()
        local_ref = resolve_prompt_template(
            "rag_qa",
            default_template="Answer using context.",
            version="v1",
            settings=settings,
        )
        assert isinstance(local_ref, PromptTemplateRef)
        assert local_ref.source == "local"
        assert len(local_ref.commit_hash) == 12

        recorder = _RecordingLangSmithClient()
        recorder.pulled_prompts["org/rag_qa:abc123"] = SimpleNamespace(
            template="Hub grounded prompt.",
            metadata={"lc_hub_commit_hash": "abc123"},
        )
        hub_ref = resolve_prompt_template(
            "rag_qa",
            default_template="Fallback.",
            hub_identifier="org/rag_qa:abc123",
            settings=settings,
            client=cast("Client", recorder),
        )
        assert hub_ref.source == "langsmith_hub"
        assert hub_ref.template == "Hub grounded prompt."
        assert hub_ref.commit_hash == "abc123"

    def test_feedback_and_batch_eval_feedback(self) -> None:
        recorder = _RecordingLangSmithClient()
        ls_client = cast("Client", recorder)
        settings = AppSettings()

        ok = record_feedback(
            "run-123",
            "user_feedback",
            score=1.0,
            value="up",
            comment="Great answer for alice@example.com",
            settings=settings,
            client=ls_client,
        )
        assert ok is True
        assert recorder.feedbacks[0]["key"] == "user_feedback"
        assert "[REDACTED_EMAIL]" in recorder.feedbacks[0]["comment"]

        count = record_batch_eval_feedback(
            "run-123",
            {"faithfulness": 0.92, "answer_relevancy": 0.88},
            {"faithfulness": True, "answer_relevancy": True},
            settings=settings,
            client=ls_client,
        )
        assert count == 2
        keys = {fb["key"] for fb in recorder.feedbacks}
        assert {"user_feedback", "eval:faithfulness", "eval:answer_relevancy"} <= keys

    def test_compute_usage_unknown_model_has_none_cost(self) -> None:
        usage = compute_usage("custom-unknown-model", input_tokens=100, output_tokens=50)
        assert usage.total_tokens == 150
        assert usage.total_cost_usd is None
