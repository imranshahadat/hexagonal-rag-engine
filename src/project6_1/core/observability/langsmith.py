"""LangSmith project-level tracing, metadata propagation, feedback, and prompts.

Centralizes all LangSmith SDK interactions for ``project6_1``:

* Environment + singleton ``langsmith.Client`` configuration with secret/PII
  anonymization, sampling rate, and non-raising error callbacks.
* :func:`trace_scope` — propagates ``thread_id``, ``session_id``, ``user_id``,
  environment, tags, and custom metadata across nested runs and correlates them
  with ``structlog`` contextvars.
* :func:`trace_span` — dual sync/async context manager creating nested LangSmith
  ``RunTree`` spans (``chain``, ``llm``, ``tool``, ``retriever``, ``embedding``,
  ``prompt``) with latency, TTFT (``first_token_time``), token/cost metadata,
  model hyperparameters, prompt versions, state transitions, and full tracebacks.
* :func:`record_feedback` / :func:`record_batch_eval_feedback` — attaches human
  (thumbs up/down) or automated DeepEval/GEval scores to a traced ``run_id``.
* :func:`resolve_prompt_template` — pulls versioned prompts from LangSmith
  Prompt Hub when configured, or attaches deterministic local version hashes.
"""

from __future__ import annotations

import hashlib
import os
import time
import traceback
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, cast

import langsmith as _langsmith
import structlog
from langsmith import Client
from langsmith.run_helpers import get_current_run_tree, get_tracing_context
from langsmith.run_helpers import trace as _ls_trace

from ..config.settings import AppSettings, get_settings
from ..logging.setup import get_logger
from .pricing import TokenUsage
from .redaction import build_langsmith_anonymizer, sanitize_payload

RunType = Literal["tool", "chain", "llm", "retriever", "embedding", "prompt", "parser"]

_tracing_context: Any = getattr(_langsmith, "tracing_context")  # noqa: B009
_log = get_logger("project6_1.observability").bind(component="langsmith")

# Process-wide cached LangSmith client keyed by effective config fingerprint so
# settings reloads (e.g. rotated API keys or changed project) rebuild cleanly.
_client_cache: Client | None = None
_client_fingerprint: tuple[Any, ...] | None = None


def _on_tracing_error(exc: Exception) -> None:
    """Never let a LangSmith transport error crash application requests."""
    _log.warning(
        "langsmith_tracing_error",
        error=f"{type(exc).__name__}: {exc}",
        error_type=type(exc).__name__,
    )


def _config_fingerprint(settings: AppSettings) -> tuple[Any, ...]:
    api_key = (
        settings.langsmith_api_key.get_secret_value()
        if settings.langsmith_api_key is not None
        else ""
    )
    key_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12] if api_key else ""
    return (
        settings.langsmith_enabled,
        key_hash,
        settings.langsmith_endpoint,
        settings.langsmith_project,
        settings.langsmith_workspace_id,
        settings.langsmith_sampling_rate,
        settings.langsmith_redact_pii,
        settings.langsmith_hide_inputs,
        settings.langsmith_hide_outputs,
    )


def configure_langsmith(settings: AppSettings | None = None) -> Client | None:
    """Configure LangSmith environment variables and return a cached ``Client``.

    Returns ``None`` when tracing is disabled or no API key is configured,
    ensuring zero network traffic in offline dev and unit-test runs.
    """
    global _client_cache, _client_fingerprint

    s = settings or get_settings()
    if not s.langsmith_enabled:
        return None

    fingerprint = _config_fingerprint(s)
    if _client_cache is not None and _client_fingerprint == fingerprint:
        return _client_cache

    api_key = s.langsmith_api_key.get_secret_value() if s.langsmith_api_key else None
    if not api_key:
        return None

    # Sync both canonical LANGSMITH_* and legacy LANGCHAIN_* variables so
    # LangChain callbacks and direct langsmith SDK calls share the same project.
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGSMITH_API_KEY"] = api_key
    os.environ["LANGCHAIN_API_KEY"] = api_key
    os.environ["LANGSMITH_ENDPOINT"] = s.langsmith_endpoint
    os.environ["LANGCHAIN_ENDPOINT"] = s.langsmith_endpoint
    os.environ["LANGSMITH_PROJECT"] = s.langsmith_project
    os.environ["LANGCHAIN_PROJECT"] = s.langsmith_project
    if s.langsmith_workspace_id:
        os.environ["LANGSMITH_WORKSPACE_ID"] = s.langsmith_workspace_id

    client = Client(
        api_url=s.langsmith_endpoint,
        api_key=api_key,
        anonymizer=build_langsmith_anonymizer(redact_pii=s.langsmith_redact_pii),
        hide_inputs=s.langsmith_hide_inputs,
        hide_outputs=s.langsmith_hide_outputs,
        tracing_sampling_rate=s.langsmith_sampling_rate,
        workspace_id=s.langsmith_workspace_id,
        tracing_error_callback=_on_tracing_error,
    )
    _client_cache = client
    _client_fingerprint = fingerprint
    _log.info(
        "langsmith_configured",
        project=s.langsmith_project,
        endpoint=s.langsmith_endpoint,
        env=s.app_env,
        redact_pii=s.langsmith_redact_pii,
        sampling_rate=s.langsmith_sampling_rate,
    )
    return client


def get_langsmith_client(settings: AppSettings | None = None) -> Client | None:
    """Return the configured LangSmith client, or ``None`` when disabled."""
    return configure_langsmith(settings)


def reset_langsmith_client() -> None:
    """Clear the cached LangSmith client (used by tests after env changes)."""
    global _client_cache, _client_fingerprint
    _client_cache = None
    _client_fingerprint = None


def flush_traces() -> None:
    """Flush queued LangSmith background trace batches before CLI exit."""
    if _client_cache is not None:
        with suppress(Exception):
            _client_cache.flush()
    with suppress(Exception):
        from langchain_core.tracers.langchain import wait_for_all_tracers

        wait_for_all_tracers()


def current_run_id() -> str | None:
    """Return the active LangSmith run UUID string, or ``None`` if untraced."""
    run_tree = get_current_run_tree()
    if run_tree is None:
        return None
    run_id = getattr(run_tree, "id", None)
    return str(run_id) if run_id is not None else None


@dataclass(frozen=True)
class TraceContext:
    """Request/turn-level observability context propagated to every nested run."""

    thread_id: str | None = None
    session_id: str | None = None
    user_id: str | None = None
    environment: str | None = None
    app_version: str | None = None
    experiment_group: str | None = None
    prompt_name: str | None = None
    prompt_version: str | None = None
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict[str, Any])

    def build_tags(self, settings: AppSettings) -> list[str]:
        """Compose deduplicated environment, default, and caller tags."""
        env_tag = f"env:{(self.environment or settings.app_env).lower()}"
        raw_tags = [env_tag, *settings.langsmith_tags, *self.tags]
        if self.experiment_group:
            raw_tags.append(f"experiment:{self.experiment_group}")
        return list(dict.fromkeys(tag for tag in raw_tags if tag))

    def build_metadata(self, settings: AppSettings) -> dict[str, Any]:
        """Compose LangSmith metadata including ``thread_id`` for Threads view."""
        meta: dict[str, Any] = {
            "environment": self.environment or settings.app_env,
            "app_version": self.app_version or settings.app_version,
        }
        if self.thread_id:
            meta["thread_id"] = self.thread_id
        if self.session_id:
            meta["session_id"] = self.session_id
        if self.user_id:
            meta["user_id"] = self.user_id
        if self.experiment_group:
            meta["experiment_group"] = self.experiment_group
        if self.prompt_name:
            meta["prompt_template"] = self.prompt_name
        if self.prompt_version:
            meta["prompt_version"] = self.prompt_version
        for key, val in self.metadata.items():
            if val is not None:
                meta[key] = val
        return meta


@contextmanager
def suppress_langchain_tracing() -> Generator[None, None, None]:
    """Temporarily disable nested LangChain auto-tracing to prevent duplicate LLM runs."""
    with _tracing_context(enabled=False):
        yield


@contextmanager
def trace_scope(
    *,
    thread_id: str | None = None,
    session_id: str | None = None,
    user_id: str | None = None,
    environment: str | None = None,
    experiment_group: str | None = None,
    prompt_name: str | None = None,
    prompt_version: str | None = None,
    tags: Sequence[str] = (),
    metadata: Mapping[str, Any] | None = None,
    project_name: str | None = None,
    settings: AppSettings | None = None,
    client: Client | None = None,
    enabled: bool | Literal["local"] | None = None,
) -> Generator[TraceContext, None, None]:
    """Propagate tags, metadata, and ``thread_id`` across nested runs and logs."""
    s = settings or get_settings()
    ctx = TraceContext(
        thread_id=thread_id,
        session_id=session_id,
        user_id=user_id,
        environment=environment or s.app_env,
        app_version=s.app_version,
        experiment_group=experiment_group,
        prompt_name=prompt_name,
        prompt_version=prompt_version,
        tags=tuple(tags),
        metadata=dict(metadata) if metadata else {},
    )
    resolved_client = client if client is not None else configure_langsmith(s)
    effective_enabled: bool | Literal["local"] = (
        enabled if enabled is not None else bool(resolved_client is not None)
    )

    resolved_tags = ctx.build_tags(s)
    sanitized_meta = sanitize_payload(
        ctx.build_metadata(s),
        redact_pii=s.langsmith_redact_pii,
    )
    resolved_meta: dict[str, Any] = (
        cast("dict[str, Any]", sanitized_meta) if isinstance(sanitized_meta, dict) else {}
    )
    resolved_project = project_name or s.langsmith_project

    # Correlate structlog entries with LangSmith trace context.
    log_bindings: dict[str, Any] = {}
    if ctx.thread_id:
        log_bindings["thread_id"] = ctx.thread_id
    if ctx.session_id:
        log_bindings["session_id"] = ctx.session_id
    if ctx.user_id:
        log_bindings["user_id"] = ctx.user_id

    if log_bindings:
        structlog.contextvars.bind_contextvars(**log_bindings)
    try:
        with _tracing_context(
            project_name=resolved_project,
            tags=resolved_tags,
            metadata=resolved_meta,
            client=resolved_client,
            enabled=effective_enabled,
        ):
            yield ctx
    finally:
        if log_bindings:
            structlog.contextvars.unbind_contextvars(*log_bindings.keys())


@dataclass(frozen=True)
class PromptTemplateRef:
    """Versioned prompt reference attached to traces (local or Prompt Hub)."""

    name: str
    version: str
    template: str
    commit_hash: str
    source: Literal["local", "langsmith_hub"] = "local"
    hub_identifier: str | None = None

    def to_metadata(self) -> dict[str, Any]:
        """Serialize prompt provenance for LangSmith run metadata."""
        meta: dict[str, Any] = {
            "prompt_template": self.name,
            "prompt_version": self.version,
            "prompt_commit": self.commit_hash,
            "prompt_source": self.source,
        }
        if self.hub_identifier:
            meta["prompt_hub_id"] = self.hub_identifier
        return meta


def resolve_prompt_template(
    name: str,
    *,
    default_template: str,
    version: str = "local-v1",
    hub_identifier: str | None = None,
    settings: AppSettings | None = None,
    client: Client | None = None,
) -> PromptTemplateRef:
    """Resolve a prompt from LangSmith Prompt Hub when configured, else local.

    Never fails: if Prompt Hub is disabled, unconfigured, or unreachable, returns
    ``default_template`` stamped with a deterministic SHA-256 content hash so
    every trace records the exact prompt version in use.
    """
    s = settings or get_settings()
    hub_id = (hub_identifier or s.langsmith_prompt_repo or "").strip() or None
    if hub_id:
        ls_client = client if client is not None else configure_langsmith(s)
        if ls_client is not None:
            try:
                pulled = cast("Any", ls_client).pull_prompt(hub_id)
                pulled_text = _extract_prompt_text(pulled)
                if pulled_text:
                    commit = str(
                        getattr(pulled, "metadata", {}).get("lc_hub_commit_hash", "")
                        if isinstance(getattr(pulled, "metadata", None), dict)
                        else ""
                    ) or _hash_prompt(pulled_text)
                    return PromptTemplateRef(
                        name=name,
                        version=hub_id,
                        template=pulled_text,
                        commit_hash=commit,
                        source="langsmith_hub",
                        hub_identifier=hub_id,
                    )
            except Exception as exc:
                _log.warning(
                    "langsmith_prompt_pull_fallback",
                    prompt_name=name,
                    hub_id=hub_id,
                    error=f"{type(exc).__name__}: {exc}",
                )

    return PromptTemplateRef(
        name=name,
        version=version,
        template=default_template,
        commit_hash=_hash_prompt(default_template),
        source="local",
        hub_identifier=hub_id,
    )


def _hash_prompt(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _extract_prompt_text(pulled: Any) -> str:
    if isinstance(pulled, str):
        return pulled
    template = getattr(pulled, "template", None)
    if isinstance(template, str) and template.strip():
        return template
    messages = getattr(pulled, "messages", None)
    if isinstance(messages, list) and messages:
        first: Any = cast("list[Any]", messages)[0]
        prompt: Any = getattr(first, "prompt", None)
        prompt_tpl = getattr(prompt, "template", None)
        if isinstance(prompt_tpl, str) and prompt_tpl.strip():
            return prompt_tpl
    return ""


class SpanHandle:
    """Mutable handle exposed inside :func:`trace_span` for rich telemetry."""

    def __init__(self, run_tree: Any | None, *, redact_pii: bool = True) -> None:
        self._run_tree = run_tree
        self._redact_pii = redact_pii
        self._started = time.perf_counter()
        self._outputs: dict[str, Any] | None = None
        self._first_token_recorded = False

    @property
    def run_id(self) -> str | None:
        """UUID string of this LangSmith run, or ``None`` if tracing is off."""
        if self._run_tree is None:
            return None
        rid = getattr(self._run_tree, "id", None)
        return str(rid) if rid is not None else None

    @property
    def elapsed_ms(self) -> float:
        """Elapsed wall-clock time in milliseconds since span start."""
        return round((time.perf_counter() - self._started) * 1000.0, 3)

    def set_outputs(self, outputs: Mapping[str, Any]) -> None:
        """Set structured outputs for the span (sanitized before export)."""
        sanitized = sanitize_payload(dict(outputs), redact_pii=self._redact_pii)
        self._outputs = sanitized if isinstance(sanitized, dict) else {"output": sanitized}
        if self._run_tree is not None:
            with suppress(Exception):
                self._run_tree.set(outputs=self._outputs)

    def set_metadata(self, metadata: Mapping[str, Any]) -> None:
        """Attach key-value metadata to this span."""
        if self._run_tree is None:
            return
        sanitized = sanitize_payload(dict(metadata), redact_pii=self._redact_pii)
        if isinstance(sanitized, dict):
            with suppress(Exception):
                self._run_tree.add_metadata(sanitized)

    def add_tags(self, tags: Sequence[str]) -> None:
        """Attach additional tags to this span."""
        if self._run_tree is None or not tags:
            return
        with suppress(Exception):
            self._run_tree.add_tags(list(tags))

    def record_llm_usage(
        self,
        usage: TokenUsage,
        *,
        model_name: str,
        provider: str,
        hyperparameters: Mapping[str, Any] | None = None,
    ) -> None:
        """Attach ``ls_model_name``, ``ls_provider``, hyperparams, and usage/cost."""
        if self._run_tree is None:
            return
        meta: dict[str, Any] = {
            "ls_model_name": model_name,
            "ls_provider": provider,
        }
        if hyperparameters:
            for key, value in hyperparameters.items():
                if value is not None:
                    meta[key] = value
        with suppress(Exception):
            self._run_tree.set(
                metadata=meta,
                usage_metadata=cast("Any", usage.to_langsmith_usage_metadata()),
            )

    def record_first_token(self, timestamp: datetime | None = None) -> None:
        """Emit LangSmith's ``new_token`` event once to populate ``first_token_time``."""
        if self._run_tree is None or self._first_token_recorded:
            return
        self._first_token_recorded = True
        ts = timestamp or datetime.now(UTC)
        with suppress(Exception):
            self._run_tree.add_event(
                {
                    "name": "new_token",
                    "time": ts.isoformat(),
                    "kwargs": {"ttft_ms": self.elapsed_ms},
                }
            )
            self._run_tree.add_metadata({"first_token_time_ms": self.elapsed_ms})

    def record_state_transition(
        self,
        stage: str,
        *,
        before: Mapping[str, Any] | None = None,
        after: Mapping[str, Any] | None = None,
        note: str = "",
    ) -> None:
        """Record an agent/workflow state or memory transition event."""
        if self._run_tree is None:
            return
        payload: dict[str, Any] = {
            "stage": stage,
            "elapsed_ms": self.elapsed_ms,
        }
        if before is not None:
            payload["before"] = sanitize_payload(dict(before), redact_pii=self._redact_pii)
        if after is not None:
            payload["after"] = sanitize_payload(dict(after), redact_pii=self._redact_pii)
        if note:
            payload["note"] = sanitize_payload(note, redact_pii=self._redact_pii)
        with suppress(Exception):
            self._run_tree.add_event(
                {
                    "name": f"state_transition:{stage}",
                    "time": datetime.now(UTC).isoformat(),
                    "kwargs": payload,
                }
            )

    def record_prompt_version(self, ref: PromptTemplateRef) -> None:
        """Attach prompt template version and commit hash metadata."""
        self.set_metadata(ref.to_metadata())

    def record_documents(self, documents: Sequence[Mapping[str, Any]]) -> None:
        """Attach retrieved RAG documents in LangSmith's retriever document format."""
        formatted: list[dict[str, Any]] = []
        for doc in documents:
            text = str(doc.get("page_content") or doc.get("text") or "")
            raw_meta = doc.get("metadata")
            meta: dict[str, Any] = (
                dict(cast("Mapping[str, Any]", raw_meta)) if isinstance(raw_meta, Mapping) else {}
            )
            if "id" in doc and "id" not in meta:
                meta["id"] = doc["id"]
            if "score" in doc and "score" not in meta:
                meta["score"] = doc["score"]
            formatted.append({"page_content": text, "metadata": meta})
        self.set_outputs({"documents": formatted, "count": len(formatted)})


class _TraceSpan:
    """Dual sync/async context manager wrapping :func:`langsmith.run_helpers.trace`."""

    def __init__(
        self,
        name: str,
        *,
        run_type: RunType = "chain",
        inputs: Mapping[str, Any] | None = None,
        tags: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
        project_name: str | None = None,
        settings: AppSettings | None = None,
        client: Client | None = None,
    ) -> None:
        self._name = name
        self._run_type: RunType = run_type
        self._inputs = dict(inputs) if inputs is not None else {}
        self._tags = list(tags)
        self._metadata = dict(metadata) if metadata is not None else {}
        self._project_name = project_name
        self._settings = settings
        self._client = client
        self._ls_cm: Any | None = None
        self._ctx_cm: Any | None = None
        self._handle: SpanHandle | None = None

    def _should_trace(self, s: AppSettings) -> tuple[bool, Client | None, bool]:
        """Return ``(active, client, needs_explicit_enabled_ctx)``."""
        if self._client is not None:
            ls_ctx = get_tracing_context()
            return True, self._client, not bool(ls_ctx.get("enabled"))
        ls_ctx = get_tracing_context()
        if ls_ctx.get("enabled"):
            ctx_client = cast("Client | None", ls_ctx.get("client"))
            return True, ctx_client or configure_langsmith(s), False
        # Honor an already-active parent RunTree (e.g. local tracing in tests).
        if get_current_run_tree() is not None:
            return True, configure_langsmith(s), False
        ls_client = configure_langsmith(s)
        return ls_client is not None, ls_client, False

    def _build_cm(self) -> tuple[Any | None, Any | None, bool]:
        s = self._settings or get_settings()
        active, ls_client, need_ctx = self._should_trace(s)
        if not active:
            return None, None, s.langsmith_redact_pii

        safe_inputs_raw = sanitize_payload(self._inputs, redact_pii=s.langsmith_redact_pii)
        safe_inputs: dict[str, Any] = (
            cast("dict[str, Any]", safe_inputs_raw)
            if isinstance(safe_inputs_raw, dict)
            else {"input": safe_inputs_raw}
        )
        safe_meta_raw = sanitize_payload(
            {
                "environment": s.app_env,
                "app_version": s.app_version,
                **self._metadata,
            },
            redact_pii=s.langsmith_redact_pii,
        )
        safe_meta: dict[str, Any] = (
            cast("dict[str, Any]", safe_meta_raw) if isinstance(safe_meta_raw, dict) else {}
        )
        all_tags = list(dict.fromkeys([f"env:{s.app_env.lower()}", *s.langsmith_tags, *self._tags]))
        ctx_cm = (
            _tracing_context(
                enabled=True,
                client=ls_client,
                project_name=self._project_name or s.langsmith_project,
            )
            if need_ctx
            else None
        )
        cm = _ls_trace(
            self._name,
            run_type=self._run_type,
            inputs=safe_inputs,
            project_name=self._project_name or s.langsmith_project,
            tags=all_tags,
            metadata=safe_meta,
            client=ls_client,
        )
        return ctx_cm, cm, s.langsmith_redact_pii

    def _finalize(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        handle = self._handle
        if handle is None:
            return
        meta: dict[str, Any] = {"latency_ms": handle.elapsed_ms}
        if exc_type is not None and exc_val is not None:
            tb_str = "".join(traceback.format_exception(exc_type, exc_val, exc_tb))
            meta["error_type"] = exc_type.__name__
            meta["error_message"] = str(exc_val)[:500]
            meta["traceback"] = tb_str[-4000:]
        handle.set_metadata(meta)

    def __enter__(self) -> SpanHandle:
        ctx_cm, cm, redact_pii = self._build_cm()
        self._ctx_cm = ctx_cm
        self._ls_cm = cm
        if ctx_cm is not None:
            ctx_cm.__enter__()
        run_tree = cm.__enter__() if cm is not None else None
        self._handle = SpanHandle(run_tree, redact_pii=redact_pii)
        return self._handle

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> Literal[False]:
        self._finalize(exc_type, exc_val, exc_tb)
        try:
            if self._ls_cm is not None:
                self._ls_cm.__exit__(exc_type, exc_val, exc_tb)
        finally:
            if self._ctx_cm is not None:
                self._ctx_cm.__exit__(exc_type, exc_val, exc_tb)
        return False

    async def __aenter__(self) -> SpanHandle:
        ctx_cm, cm, redact_pii = self._build_cm()
        self._ctx_cm = ctx_cm
        self._ls_cm = cm
        if ctx_cm is not None:
            ctx_cm.__enter__()
        run_tree = await cm.__aenter__() if cm is not None else None
        self._handle = SpanHandle(run_tree, redact_pii=redact_pii)
        return self._handle

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> Literal[False]:
        self._finalize(exc_type, exc_val, exc_tb)
        try:
            if self._ls_cm is not None:
                await self._ls_cm.__aexit__(exc_type, exc_val, exc_tb)
        finally:
            if self._ctx_cm is not None:
                self._ctx_cm.__exit__(exc_type, exc_val, exc_tb)
        return False


def trace_span(
    name: str,
    *,
    run_type: RunType = "chain",
    inputs: Mapping[str, Any] | None = None,
    tags: Sequence[str] = (),
    metadata: Mapping[str, Any] | None = None,
    project_name: str | None = None,
    settings: AppSettings | None = None,
    client: Client | None = None,
) -> _TraceSpan:
    """Create a nested LangSmith span (usable with both ``with`` and ``async with``)."""
    return _TraceSpan(
        name,
        run_type=run_type,
        inputs=inputs,
        tags=tags,
        metadata=metadata,
        project_name=project_name,
        settings=settings,
        client=client,
    )


def record_feedback(
    run_id: str,
    key: str,
    *,
    score: float | int | bool | None = None,
    value: Any = None,
    comment: str | None = None,
    source_type: str = "api",
    correction: dict[str, Any] | None = None,
    settings: AppSettings | None = None,
    client: Client | None = None,
) -> bool:
    """Attach a human (e.g. thumbs up/down) or evaluator score to a LangSmith run."""
    if not run_id:
        return False
    s = settings or get_settings()
    ls_client = client if client is not None else configure_langsmith(s)
    if ls_client is None:
        return False
    safe_comment = (
        str(sanitize_payload(comment, redact_pii=s.langsmith_redact_pii))
        if comment is not None
        else None
    )
    try:
        cast("Any", ls_client).create_feedback(
            run_id=run_id,
            key=key,
            score=score,
            value=value,
            comment=safe_comment,
            feedback_source_type=source_type,
            correction=correction,
        )
        return True
    except Exception as exc:
        _log.warning(
            "langsmith_feedback_failed",
            run_id=run_id,
            key=key,
            error=f"{type(exc).__name__}: {exc}",
        )
        return False


def record_batch_eval_feedback(
    run_id: str,
    scores: Mapping[str, float],
    pass_fail: Mapping[str, bool] | None = None,
    *,
    comment: str | None = None,
    settings: AppSettings | None = None,
    client: Client | None = None,
) -> int:
    """Push multiple automated evaluation metric scores onto one LangSmith run."""
    if not run_id or not scores:
        return 0
    recorded = 0
    for metric_key, metric_score in scores.items():
        passed = pass_fail.get(metric_key) if pass_fail is not None else None
        metric_comment = comment
        if passed is not None:
            status = "PASS" if passed else "FAIL"
            metric_comment = f"{status}" + (f" — {comment}" if comment else "")
        ok = record_feedback(
            run_id,
            f"eval:{metric_key}",
            score=float(metric_score),
            value="pass" if passed is True else ("fail" if passed is False else None),
            comment=metric_comment,
            source_type="model",
            settings=settings,
            client=client,
        )
        if ok:
            recorded += 1
    return recorded
