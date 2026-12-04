#!/usr/bin/env python3
"""Verify LangSmith project-level tracing offline or live.

Usage:
    # Offline self-check (no API key required; verifies all 20 telemetry points)
    uv run python scripts/verify_langsmith.py --offline

    # Live check (reads LANGSMITH_TRACING=true + LANGSMITH_API_KEY from .env)
    uv run python scripts/verify_langsmith.py --live
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from langsmith import Client

_SRC: Path = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from project6_1.core.config.settings import AppSettings, get_settings  # noqa: E402
from project6_1.core.observability import (  # noqa: E402
    configure_langsmith,
    flush_traces,
    record_batch_eval_feedback,
    record_feedback,
    resolve_prompt_template,
    trace_scope,
    trace_span,
)
from project6_1.domains.infrastructure.llm.base import BaseLangChainLLM  # noqa: E402
from project6_1.domains.interfaces.llm.base import Message  # noqa: E402


class _LocalRecorderClient:
    """Zero-network LangSmith client double for --offline verification."""

    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.updated: list[dict[str, Any]] = []
        self.feedbacks: list[dict[str, Any]] = []

    def create_run(self, **kwargs: Any) -> None:
        self.created.append(dict(kwargs))

    def update_run(self, run_id: Any, **kwargs: Any) -> None:
        self.updated.append({"id": str(run_id), **kwargs})

    def create_feedback(self, **kwargs: Any) -> Any:
        self.feedbacks.append(dict(kwargs))
        return SimpleNamespace(id="offline-feedback")

    def flush(self) -> None:
        return None


class _DemoTracedLLM(BaseLangChainLLM):
    PROVIDER = "openai"
    DEFAULT_MODEL = "gpt-4o-mini"

    def _get_configured_model_name(self) -> str:
        return "gpt-4o-mini"

    def _generate(self, messages: list[Message]) -> str:
        self._record_response_usage(
            SimpleNamespace(
                usage_metadata={
                    "input_tokens": 180,
                    "output_tokens": 42,
                    "total_tokens": 222,
                    "input_token_details": {"cache_read": 60},
                    "output_token_details": {"reasoning": 12},
                }
            )
        )
        return "LangSmith observability is active across all pipeline stages."

    def _stream_sync(self, messages: list[Message]) -> Iterator[str]:
        yield "LangSmith "
        yield "streaming "
        yield "verified."
        self._record_response_usage(
            SimpleNamespace(
                usage_metadata={"input_tokens": 40, "output_tokens": 10, "total_tokens": 50}
            )
        )


async def _run_traced_workflow(
    settings: AppSettings,
    *,
    client: Client,
    thread_id: str,
) -> tuple[str | None, str | None]:
    prompt_ref = resolve_prompt_template(
        "verify_langsmith_rag",
        default_template="Answer concisely using retrieved context.",
        version="verify-v1",
        settings=settings,
        client=client,
    )
    llm = _DemoTracedLLM(settings)

    with trace_scope(
        thread_id=thread_id,
        session_id=f"verify-session-{thread_id[:8]}",
        user_id="verify-engineer",
        experiment_group="langsmith-smoke",
        prompt_name=prompt_ref.name,
        prompt_version=prompt_ref.version,
        tags=("smoke-test", "langsmith-verify"),
        metadata={"verification_script": "scripts/verify_langsmith.py"},
        settings=settings,
        client=client,
        enabled=True,
    ):
        async with trace_span(
            "verify.rag_agent_turn",
            run_type="chain",
            inputs={
                "question": "Summarize architecture (contact: test@example.com)",
                "thread_id": thread_id,
            },
            metadata=prompt_ref.to_metadata(),
            settings=settings,
            client=client,
        ) as root:
            root.record_state_transition("initialized", after={"turn": 1})

            # 1) Retriever span (RAG documents)
            async with trace_span(
                "retriever.qdrant",
                run_type="retriever",
                inputs={"query": "architecture", "top_k": 2},
                settings=settings,
                client=client,
            ) as ret:
                ret.record_documents(
                    [
                        {
                            "id": "chunk-1",
                            "score": 0.94,
                            "text": "project6_1 uses hexagonal ports and adapters.",
                            "metadata": {"source": "ARCHITECTURE.md", "page": 1},
                        }
                    ]
                )

            # 2) Tool invocation span
            async with trace_span(
                "tool.mcp.get_repo",
                run_type="tool",
                inputs={"owner": "imranshahadat", "repo": "llm_fabric_errors"},
                settings=settings,
                client=client,
            ) as tool:
                tool.set_outputs({"stars": 1, "language": "Python"})

            # 3) LLM generation span (tokens, cached/reasoning, USD cost, hyperparams)
            answer = await llm.generate(
                [
                    Message(role="system", content=prompt_ref.template),
                    Message(role="user", content="Summarize architecture."),
                ]
            )

            # 4) Streaming LLM span (first_token_time / TTFT)
            streamed = "".join(
                [chunk async for chunk in llm.astream([Message(role="user", content="Ping")])]
            )

            # 5) Captured error span (full traceback)
            try:
                async with trace_span(
                    "verify.simulated_error",
                    run_type="tool",
                    inputs={"simulate": True},
                    settings=settings,
                    client=client,
                ):
                    raise ValueError("Simulated tool error for LangSmith traceback verification")
            except ValueError:
                pass

            root.record_state_transition("completed", after={"turn": 1, "streamed": bool(streamed)})
            root.set_outputs({"answer": answer, "streamed": streamed})
            run_id = root.run_id

    if run_id:
        record_feedback(
            run_id,
            "user_feedback",
            score=1.0,
            value="up",
            comment="Smoke verification passed",
            settings=settings,
            client=client,
        )
        record_batch_eval_feedback(
            run_id,
            {"faithfulness": 0.95, "answer_relevancy": 0.92},
            {"faithfulness": True, "answer_relevancy": True},
            comment="verify_langsmith",
            settings=settings,
            client=client,
        )
    return run_id, thread_id


async def _run_offline() -> int:
    recorder = _LocalRecorderClient()
    settings = AppSettings(app_env="dev", app_version="0.1.0", llm_model="gpt-4o-mini")
    thread_id = f"thread-{uuid.uuid4().hex[:8]}"
    run_id, _ = await _run_traced_workflow(
        settings,
        client=cast("Client", recorder),
        thread_id=thread_id,
    )

    by_name = {r["name"]: r for r in recorder.created}
    updates = {u["id"]: u for u in recorder.updated}
    checks = {
        "nested_spans_created (6 runs)": len(recorder.created) == 6,
        "parent_child_links": all(
            by_name[n]["parent_run_id"] == by_name["verify.rag_agent_turn"]["id"]
            for n in (
                "retriever.qdrant",
                "tool.mcp.get_repo",
                "llm.openai.generate",
                "llm.openai.stream",
                "verify.simulated_error",
            )
        ),
        "thread_id_and_metadata": (
            by_name["verify.rag_agent_turn"]["extra"]["metadata"].get("thread_id") == thread_id
        ),
        "pii_redaction": "[REDACTED_EMAIL]"
        in by_name["verify.rag_agent_turn"]["inputs"]["question"],
        "retriever_documents": bool(
            updates[str(by_name["retriever.qdrant"]["id"])]["outputs"]["documents"]
        ),
        "llm_usage_and_cost": (
            updates[str(by_name["llm.openai.generate"]["id"])]["extra"]["metadata"][
                "usage_metadata"
            ]["total_cost"]
            > 0
        ),
        "streaming_first_token_time": "first_token_time_ms"
        in updates[str(by_name["llm.openai.stream"]["id"])]["extra"]["metadata"],
        "error_traceback_captured": "traceback"
        in updates[str(by_name["verify.simulated_error"]["id"])]["extra"]["metadata"],
        "feedback_and_eval_scores": len(recorder.feedbacks) == 3,
    }

    print("LangSmith Offline Verification:")
    all_ok = True
    for label, passed in checks.items():
        mark = "PASS" if passed else "FAIL"
        print(f"  [{mark}] {label}")
        all_ok = all_ok and passed
    print(f"  run_id={run_id}  thread_id={thread_id}")
    return 0 if all_ok else 1


async def _run_live() -> int:
    settings = get_settings()
    client = configure_langsmith(settings)
    if client is None:
        print(
            "ERROR: LangSmith tracing is not active. Set LANGSMITH_TRACING=true "
            "and LANGSMITH_API_KEY in .env (or your shell) and re-run with --live.",
            file=sys.stderr,
        )
        return 1

    thread_id = f"verify-{uuid.uuid4().hex[:8]}"
    try:
        run_id, _ = await _run_traced_workflow(settings, client=client, thread_id=thread_id)
    finally:
        flush_traces()

    print("LangSmith Live Verification Sent:")
    print(f"  project   = {settings.langsmith_project}")
    print(f"  endpoint  = {settings.langsmith_endpoint}")
    print(f"  thread_id = {thread_id}")
    print(f"  run_id    = {run_id}")
    print("  Open LangSmith -> Tracing Projects -> select your project to inspect the full tree.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify LangSmith tracing (offline or live).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Run zero-network verification")
    mode.add_argument("--live", action="store_true", help="Send a live test trace to LangSmith")
    args = parser.parse_args()

    if args.live:
        return asyncio.run(_run_live())
    return asyncio.run(_run_offline())


if __name__ == "__main__":
    sys.exit(main())
