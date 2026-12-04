#!/usr/bin/env python3
"""Terminal GitHub Q&A: ask about your repositories through the MCP agent.

Pipeline per question (exactly what this verifies):
  prompt -> security screen -> Gemini function calling -> [GitHub MCP server]
        -> per-call guards (allowlist, rug-pull check, args gate, write policy)
        -> scanned + redacted answer + audit trail

Usage (from the project root):
    uv sync --extra mcp                       # one-time: fastmcp + google-genai
    uv run python scripts/github_chat.py      # interactive session
    uv run python scripts/github_chat.py -q "what are my most starred repos?"

In-session commands:
    /audit    show the security audit trail of the last answer
    /quit     exit
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from pathlib import Path

# Make src/ importable when the script is run from the project root.
_SRC: Path = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from project6_1.core.config.settings import get_settings  # noqa: E402
from project6_1.core.exceptions.base import APIKeyMissingError  # noqa: E402
from project6_1.core.observability import (  # noqa: E402
    configure_langsmith,
    flush_traces,
    record_feedback,
)
from project6_1.domains.infrastructure.mcp_github.agent import (  # noqa: E402
    AgentAnswer,
    build_github_agent,
)

BANNER = r"""
│  GitHub Q&A — ask anything about your repositories (read-only)
│  /audit for security trail · /feedback up|down [note] · /quit to exit
"""


def _print_answer(answer: AgentAnswer) -> None:
    print("\n──────── ANSWER ────────")
    print(answer.text)
    print(f"\n(tokens in≈{answer.input_tokens} out≈{answer.output_tokens})")
    if answer.run_id:
        print(f"(langsmith run_id={answer.run_id})")
    print("──────── AUDIT TRAIL ────────")
    for line in answer.audit:
        print(line)


async def _one_shot(
    question: str,
    *,
    thread_id: str | None = None,
    user_id: str | None = None,
) -> None:
    settings = get_settings()
    configure_langsmith(settings)
    agent = build_github_agent(settings)
    try:
        _print_answer(
            await agent.ask(
                question,
                thread_id=thread_id or str(uuid.uuid4()),
                user_id=user_id,
            )
        )
    finally:
        flush_traces()


async def _interactive(
    *,
    thread_id: str | None = None,
    user_id: str | None = None,
) -> None:
    settings = get_settings()
    configure_langsmith(settings)
    agent = build_github_agent(settings)
    active_thread_id = thread_id or str(uuid.uuid4())
    session_id = str(uuid.uuid4())
    print(BANNER)
    print(
        f"  thread={active_thread_id}  langsmith={'on' if settings.langsmith_enabled else 'off'}\n"
    )
    last: AgentAnswer | None = None
    try:
        while True:
            try:
                question = await asyncio.to_thread(input, "you> ")
                question = question.strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if not question:
                continue
            if question in ("/quit", "/exit", "/q"):
                return
            if question == "/audit":
                if last is None:
                    print("(no answer yet)")
                else:
                    for line in last.audit:
                        print(line)
                continue
            if question.startswith("/feedback"):
                parts = question.split(maxsplit=2)
                if len(parts) < 2 or parts[1].lower() not in ("up", "down"):
                    print("  usage: /feedback up|down [optional comment]")
                    continue
                if last is None or not last.run_id:
                    print("  no traced answer yet (enable LANGSMITH_TRACING=true).")
                    continue
                score = 1.0 if parts[1].lower() == "up" else 0.0
                comment = parts[2] if len(parts) > 2 else None
                ok = record_feedback(
                    last.run_id,
                    "user_feedback",
                    score=score,
                    value=parts[1].lower(),
                    comment=comment,
                    settings=settings,
                )
                print(
                    f"  feedback recorded ({parts[1].lower()}, run={last.run_id})"
                    if ok
                    else "  feedback skipped (LangSmith tracing disabled or unreachable)."
                )
                continue
            last = await agent.ask(
                question,
                thread_id=active_thread_id,
                session_id=session_id,
                user_id=user_id,
            )
            _print_answer(last)
    finally:
        flush_traces()


def main() -> None:
    parser = argparse.ArgumentParser(description="GitHub Q&A via MCP (read-only).")
    parser.add_argument("-q", "--question", help="one-shot question, then exit")
    parser.add_argument("--thread-id", help="LangSmith thread_id to group multi-turn runs")
    parser.add_argument("--user-id", help="user_id metadata attached to LangSmith traces")
    args = parser.parse_args()
    try:
        if args.question:
            asyncio.run(_one_shot(args.question, thread_id=args.thread_id, user_id=args.user_id))
        else:
            asyncio.run(_interactive(thread_id=args.thread_id, user_id=args.user_id))
    except APIKeyMissingError as error:
        print(f"Missing credential: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
