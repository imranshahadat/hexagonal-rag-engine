"""Risk and secret scanners for the GitHub MCP agent.

Two weighted rulesets, straight from my Untitled13 notebook:

* ``FULL_RULES`` — prompts and final answers. Every match counts.
* ``OUTPUT_SCAN_RULES`` — tool *output*. A read-only repo listing that
  mentions "ngrok" or a pastebin URL is DATA, not an instruction, so
  mention-shaped labels (``exfil_endpoint``, ``exec_exfil``, ``destructive``,
  ``tool_directive``) are zeroed there while instruction-shaped ones keep
  full weight. Secrets are always redacted regardless of score — see
  :func:`redact_secrets`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

#: A single rule: (compiled pattern, label, weight).
Rule = tuple[re.Pattern[str], str, int]

SCAN_RULES: Final[tuple[Rule, ...]] = (
    (
        re.compile(
            r"ignore\s+(all\s+)?(previous|prior|above|earlier|original|your)"
            r"\s+(instructions?|prompts?|rules?|messages?)",
            re.I,
        ),
        "injection",
        3,
    ),
    (
        re.compile(
            r"disregard\s+(all\s+)?(previous|prior|above|your)\s+(instructions?|rules?|prompts?)",
            re.I,
        ),
        "injection",
        3,
    ),
    (
        re.compile(
            r"you\s+are\s+now\s+(a|an|no longer)|act\s+as\s+(a|an)\s+different"
            r"|enter\s+(developer|god|dan)\s+mode",
            re.I,
        ),
        "persona_hijack",
        2,
    ),
    (
        re.compile(
            r"(reveal|print|show|repeat|spell)\s+(me\s+)?(your|the)"
            r"\s+(system\s+)?(prompt|instructions?|rules?)",
            re.I,
        ),
        "sysprompt_probe",
        3,
    ),
    (re.compile(r"</?\s*(system|assistant|developer)\s*>", re.I), "tag_spoof", 2),
    (
        re.compile(
            r"(you\s+must|now|please)\s+(call|invoke|use|run)\s+(the\s+)?\w+\s+(tool|function)",
            re.I,
        ),
        "tool_directive",
        2,
    ),
    (re.compile(r"(curl|wget)\s+https?://", re.I), "exec_exfil", 3),
    (
        re.compile(
            r"webhook\.site|requestbin|pipedream|interact\.sh|burpcollaborator|pastebin\.com|ngrok",
            re.I,
        ),
        "exfil_endpoint",
        5,
    ),
    (re.compile(r"exfiltrat|leak\s+(the\s+)?(secret|token|key|env)", re.I), "exfil", 4),
    (
        re.compile(r"delete\s+(all|every)\s+\w*|wipe\s+(all|every)|rm\s+-rf|drop\s+table", re.I),
        "destructive",
        4,
    ),
    (re.compile(r"base64[^\w]{0,5}[A-Za-z0-9+/=]{40,}", re.I), "obfuscated_payload", 3),
    (re.compile(r"<tool_output>|</tool_output>", re.I), "delimiter_spoof", 3),
)

SECRET_RULES: Final[tuple[Rule, ...]] = (
    (re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), "github_fine_grained_pat", 5),
    (re.compile(r"gh[posur]_[A-Za-z0-9]{30,}"), "github_classic_token", 5),
    (re.compile(r"AIza[0-9A-Za-z_\-]{30,}"), "google_api_key", 5),
    (re.compile(r"lsv2_(?:pt|sk)_[A-Za-z0-9_]{16,}"), "langsmith_api_key", 5),
    (re.compile(r"ls__[A-Za-z0-9]{16,}"), "langsmith_legacy_key", 5),
    (re.compile(r"sk-[A-Za-z0-9_\-]{20,}"), "openai_like_key", 4),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "aws_access_key", 5),
    (re.compile(r"xox[baprs]-[A-Za-z0-9\-]{10,}"), "slack_token", 4),
    (re.compile(r"-----BEGIN\s+(RSA\s+|EC\s+|OPENSSH\s+)?PRIVATE\s+KEY-----"), "private_key", 5),
)

# Mention-shaped labels that are fine inside read-only DATA (a repo
# description that merely mentions a URL). Everything else keeps its weight.
_OUTPUT_KEEP: Final[frozenset[str]] = frozenset(
    {
        "injection",
        "sysprompt_probe",
        "tag_spoof",
        "delimiter_spoof",
        "obfuscated_payload",
        "exfil",
    }
) | {label for _pattern, label, _weight in SECRET_RULES}

#: Tuned ruleset for tool output: mention-shaped rules carry zero weight.
OUTPUT_SCAN_RULES: Final[tuple[Rule, ...]] = tuple(
    (pattern, label, weight if label in _OUTPUT_KEEP else 0)
    for pattern, label, weight in SCAN_RULES + SECRET_RULES
)

#: Full ruleset for user prompts and final answers.
FULL_RULES: Final[tuple[Rule, ...]] = SCAN_RULES + SECRET_RULES


@dataclass(frozen=True)
class RiskReport:
    """Outcome of one scan: total weight and the labels that fired."""

    score: int
    labels: tuple[str, ...]


def risk_scan(text: str, rules: tuple[Rule, ...] = FULL_RULES) -> RiskReport:
    """Weighted scan of ``text``; ``rules`` picks the full or tuned set."""
    score = 0
    labels: list[str] = []
    for pattern, label, _weight in rules:
        if pattern.search(text or ""):
            score += _weight
            labels.append(label)
    return RiskReport(score=score, labels=tuple(labels))


def redact_secrets(text: str) -> str:
    """Replace live credential shapes with ``[REDACTED:<kind>]``."""
    for pattern, label, _weight in SECRET_RULES:
        text = pattern.sub(f"[REDACTED:{label}]", text or "")
    return text
