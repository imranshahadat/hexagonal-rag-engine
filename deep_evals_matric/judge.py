"""Judge LLM construction.

Any OpenAI-compatible provider can act as the DeepEval judge: OpenAI,
OpenRouter, the Vercel AI Gateway, or a custom endpoint (Ollama, vLLM,
LiteLLM proxy, Groq, Together, ...). They all reuse DeepEval's own
``OpenAIModel`` (which brings retries, timeouts, cost tracking and secret
handling) pointed at the provider's ``base_url``.

``MockJudge`` is a deterministic offline judge for CI: given a pydantic
response schema it returns a schema-conforming JSON string, so the whole
pipeline (including GEval) runs without any network access.
"""

from __future__ import annotations

import json
import logging
from enum import Enum
from types import UnionType
from typing import Any, Literal, Union, get_args, get_origin

from deepeval.models import DeepEvalBaseLLM, OpenAIModel
from pydantic import BaseModel, ValidationError

from .config import EvalConfigError, JudgeConfig, JudgeProvider

logger = logging.getLogger(__name__)


def create_judge(config: JudgeConfig) -> DeepEvalBaseLLM:
    """Build the judge LLM described by ``config``.

    Raises :class:`EvalConfigError` when the provider client cannot be
    initialized, so misconfiguration fails before any case is evaluated.
    """
    if config.provider is JudgeProvider.MOCK:
        logger.info("Using offline MockJudge (deterministic, for CI/testing)")
        return MockJudge()

    logger.info(
        "Using %s judge model %r (base_url=%s)",
        config.provider.value,
        config.model,
        config.base_url or "default",
    )
    try:
        return OpenAIModel(
            model=config.model,
            api_key=config.api_key,
            base_url=config.base_url,
            temperature=config.temperature,
        )
    except Exception as exc:
        raise EvalConfigError(
            f"Failed to initialize {config.provider.value} judge {config.model!r}: {exc}"
        ) from exc


class MockJudge(DeepEvalBaseLLM):
    """Deterministic judge for offline runs.

    ``generate`` returns a JSON string conforming to the requested pydantic
    schema (DeepEval parses it via its JSON fallback path). Numeric scores
    default to 8 out of 10, which GEval normalizes to 0.8.
    """

    def __init__(self, model_name: str = "mock-judge") -> None:
        # Replicates DeepEvalBaseLLM.__init__ (name + load_model) without its
        # ``*args, **kwargs`` signature so this stays strictly typed.
        self.name = model_name
        self.model = self.load_model()
        self.model_name = model_name

    def load_model(self, *args: Any, **kwargs: Any) -> MockJudge:
        return self

    def get_model_name(self, *args: Any, **kwargs: Any) -> str:
        return self.model_name

    def generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
        **kwargs: Any,
    ) -> str:
        return self._respond(schema)

    async def a_generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
        **kwargs: Any,
    ) -> str:
        return self._respond(schema)

    def supports_log_probs(self) -> bool:
        return False

    def _respond(self, schema: type[BaseModel] | None) -> str:
        if schema is None:
            return "mock judge response"
        try:
            payload = fill_schema(schema)
        except ValidationError as exc:
            raise EvalConfigError(
                f"MockJudge could not fill schema {schema.__name__}: {exc}"
            ) from exc
        return json.dumps(payload)


def fill_schema(schema: type[BaseModel]) -> dict[str, Any]:
    """Build a valid payload for an arbitrary pydantic schema."""
    data: dict[str, Any] = {}
    for name, info in schema.model_fields.items():
        data[name] = _fill_value(info.annotation)
    schema.model_validate(data)  # fail fast on unsupported shapes
    return data


def _fill_value(annotation: Any) -> Any:
    """Produce a valid value for ``annotation`` (defaults, no randomness)."""
    if annotation is None or annotation is type(None):
        return None

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is None:  # plain annotation
        if isinstance(annotation, type):
            if issubclass(annotation, BaseModel):
                return fill_schema(annotation)
            if issubclass(annotation, Enum):
                return next(iter(annotation))
        return _scalar_value(annotation)

    if origin is Literal:
        return args[0] if args else "mock"

    # Unions (typing.Union and PEP 604 ``X | Y``): first non-None choice.
    if origin is Union or origin is UnionType:
        non_none = [arg for arg in args if arg is not type(None)]
        return _fill_value(non_none[0] if non_none else str)

    if origin in (list, tuple, set, frozenset):
        item = args[0] if args else str
        return [_fill_value(item)]

    if origin is dict:
        return {"key": "mock value"}

    # Fall back to a scalar for anything else (e.g. Any).
    return _scalar_value(annotation)


def _scalar_value(annotation: Any) -> Any:
    if annotation is bool:
        return True
    if annotation is int:
        return 8
    if annotation is float:
        return 8.0  # GEval's 0-10 rubric scale; normalizes to 0.8
    return "mock response"
