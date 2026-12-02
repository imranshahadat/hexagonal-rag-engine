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
from pathlib import Path

# Make src/ importable when the script is run from the project root.
_SRC: Path = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from project6_1.core.config.settings import get_settings  # noqa: E402
from project6_1.core.exceptions.base import APIKeyMissingError  # noqa: E402
from project6_1.domains.infrastructure.mcp_github.agent import (  # noqa: E402
    AgentAnswer,
    build_github_agent,
)

BANNER = r"""
│  GitHub Q&A — ask anything about your repositories (read-only)
│  /audit for the last security trail · /quit to exit
"""


def _print_answer(answer: AgentAnswer) -> None:
    print("\n──────── ANSWER ────────")
    print(answer.text)
    print(f"\n(tokens in≈{answer.input_tokens} out≈{answer.output_tokens})")
    print("──────── AUDIT TRAIL ────────")
    for line in answer.audit:
        print(line)


async def _one_shot(question: str) -> None:
    agent = build_github_agent(get_settings())
    _print_answer(await agent.ask(question))


async def _interactive() -> None:
    agent = build_github_agent(get_settings())
    print(BANNER)
    last: AgentAnswer | None = None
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
        last = await agent.ask(question)
        _print_answer(last)


def main() -> None:
    parser = argparse.ArgumentParser(description="GitHub Q&A via MCP (read-only).")
    parser.add_argument("-q", "--question", help="one-shot question, then exit")
    args = parser.parse_args()
    try:
        if args.question:
            asyncio.run(_one_shot(args.question))
        else:
            asyncio.run(_interactive())
    except APIKeyMissingError as error:
        print(f"Missing credential: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
