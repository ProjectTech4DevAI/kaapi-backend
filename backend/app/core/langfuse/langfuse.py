import json
import logging
import threading
from collections.abc import Callable
from functools import wraps
from typing import Any

from langfuse import Langfuse, LangfuseOtelSpanAttributes
from langfuse._client.span import LangfuseSpan
from langfuse.api.core.api_error import ApiError
from opentelemetry.sdk.trace import TracerProvider

from app.models.llm import (
    AudioOutput,
    LLMCallResponse,
    NativeCompletionConfig,
    QueryParams,
    TextOutput,
)

logger = logging.getLogger(__name__)

_LANGFUSE_TRACER_PROVIDER: TracerProvider | None = None
_LANGFUSE_TRACER_PROVIDER_LOCK = threading.Lock()


def get_langfuse_tracer_provider() -> TracerProvider:
    """Isolated OTel provider for Langfuse so LLM spans never reach Sentry.

    Sentry's SpanProcessor sits on the global provider and exports every span
    with no per-project filter; sharing it surfaces each Langfuse span in Sentry
    as a duplicate root trace. Langfuse's own processors filter by public_key, so
    one shared isolated provider stays multi-tenant safe.
    """
    global _LANGFUSE_TRACER_PROVIDER
    if _LANGFUSE_TRACER_PROVIDER is None:
        with _LANGFUSE_TRACER_PROVIDER_LOCK:
            if _LANGFUSE_TRACER_PROVIDER is None:
                _LANGFUSE_TRACER_PROVIDER = TracerProvider()
    return _LANGFUSE_TRACER_PROVIDER


def format_langfuse_error(exc: Exception) -> str:
    """Return a concise message for a Langfuse SDK exception.

    Langfuse 4.x's ``ApiError.__str__`` dumps the full HTTP response including
    every response header, e.g.::

        headers: {'date': ..., 'etag': ...}, status_code: 404, body: {...}

    For user-facing/log error messages we only want the actionable parts, so we
    drop the headers and keep ``status_code`` and ``body`` (matching the 2.x
    string format). Non-API exceptions fall back to ``str(exc)``.
    """
    if isinstance(exc, ApiError):
        return f"status_code: {exc.status_code}, body: {exc.body}"
    return str(exc)


def _serialize(value: Any) -> str:
    """Serialize a trace attribute value to a JSON string for OTel span attributes."""
    try:
        return json.dumps(value, default=str)
    except (TypeError, ValueError):
        return str(value)


def set_trace_attributes(
    span: LangfuseSpan,
    *,
    name: str | None = None,
    input: Any = None,
    output: Any = None,
    session_id: str | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Set trace-level attributes on a root span's underlying OTel span.

    v4 has no public imperative setter for trace session_id/tags/metadata (it steers
    callers to the ``propagate_attributes`` context manager, which doesn't fit an
    imperative, method-by-method tracing lifecycle), so we write the public OTel
    attribute keys (``LangfuseOtelSpanAttributes.TRACE_*``) directly on the root span.
    Trace metadata round-trips per-key as ``langfuse.trace.metadata.<key>``.
    """
    attrs: dict[str, Any] = {}
    if name is not None:
        attrs[LangfuseOtelSpanAttributes.TRACE_NAME] = name
    if input is not None:
        attrs[LangfuseOtelSpanAttributes.TRACE_INPUT] = _serialize(input)
    if output is not None:
        attrs[LangfuseOtelSpanAttributes.TRACE_OUTPUT] = _serialize(output)
    if session_id is not None:
        attrs[LangfuseOtelSpanAttributes.TRACE_SESSION_ID] = session_id
    if tags:
        attrs[LangfuseOtelSpanAttributes.TRACE_TAGS] = tags
    if metadata:
        for key, value in metadata.items():
            attrs[f"{LangfuseOtelSpanAttributes.TRACE_METADATA}.{key}"] = (
                value if isinstance(value, str) else _serialize(value)
            )
    if attrs:
        span._otel_span.set_attributes(attrs)


def extract_response_output(
    llm_output: TextOutput | AudioOutput | None,
) -> str | dict[str, Any]:
    """Extract output value from LLM output for logging/tracing.

    Args:
        llm_output: The output (TextOutput, AudioOutput, or None)

    Returns:
        String value for text output, or dict with metadata for audio output
    """
    if not llm_output:
        return ""

    if isinstance(llm_output, TextOutput):
        return llm_output.content.value
    elif isinstance(llm_output, AudioOutput):
        # For audio, return metadata instead of the full base64 data
        return {
            "type": "audio",
            "format": llm_output.content.format,
            "mime_type": llm_output.content.mime_type,
            "length": len(llm_output.content.value),
        }
    return str(llm_output)


def observe_llm_execution(
    session_id: str | None = None,
    credentials: dict | None = None,
) -> Callable:
    """Decorator to add Langfuse observability to LLM provider execute methods.

    Args:
        credentials: Langfuse credentials with public_key, secret_key, and host
        session_id: Session ID for grouping traces (conversation_id)

    Usage:
        decorated_execute = observe_llm_execution(
            credentials=langfuse_creds,
            session_id=conversation_id
        )(provider_instance.execute)
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(
            completion_config: NativeCompletionConfig, query: QueryParams, **kwargs
        ):
            if not credentials:
                return func(completion_config, query, **kwargs)

            try:
                # v4 caches one client per public_key; passing explicit creds keeps
                # this multi-tenant. Never use bare get_client() — with multiple
                # projects in-process it returns a disabled no-op client.
                langfuse = Langfuse(
                    public_key=credentials.get("public_key"),
                    secret_key=credentials.get("secret_key"),
                    host=credentials.get("host"),
                    tracer_provider=get_langfuse_tracer_provider(),
                )
                logger.info(
                    f"[observe_llm_execution] Tracing enabled | session_id={session_id or 'auto'}"
                )
            except Exception as e:
                logger.warning(
                    f"[observe_llm_execution] Failed to initialize client: {format_langfuse_error(e)}"
                )
                return func(completion_config, query, **kwargs)

            failed = False

            def langfuse_call(fn, *args, **kwargs):
                nonlocal failed
                if failed:
                    return None
                try:
                    return fn(*args, **kwargs)
                except Exception as e:
                    logger.warning(
                        f"[observe_llm_execution] {getattr(fn, '__name__', 'operation')} failed: {format_langfuse_error(e)}"
                    )
                    failed = True
                    return None

            trace = langfuse_call(
                langfuse.start_observation,
                as_type="span",
                name="unified-llm-call",
                input=query.input,
            )
            if trace:
                langfuse_call(
                    set_trace_attributes,
                    trace,
                    name="unified-llm-call",
                    input=query.input,
                    tags=[completion_config.provider],
                )

            generation = None
            if trace:
                generation = langfuse_call(
                    trace.start_observation,
                    as_type="generation",
                    name=f"{completion_config.provider}-completion",
                    input=query.input,
                    model=(
                        completion_config.params.get("model")
                        if isinstance(completion_config.params, dict)
                        else getattr(completion_config.params, "model", None)
                    ),
                )

            response: LLMCallResponse | None
            error: str | None
            response, error = func(completion_config, query, **kwargs)

            if response:
                if generation:
                    langfuse_call(
                        generation.update,
                        output={
                            "status": "success",
                            "output": extract_response_output(response.response.output),
                        },
                        usage_details={
                            "input": response.usage.input_tokens,
                            "output": response.usage.output_tokens,
                        },
                        model=response.response.model,
                    )
                    langfuse_call(generation.end)
                if trace:
                    langfuse_call(
                        set_trace_attributes,
                        trace,
                        output={
                            "status": "success",
                            "output": extract_response_output(response.response.output),
                        },
                        session_id=session_id or response.response.conversation_id,
                    )
                    langfuse_call(trace.end)
            else:
                error_msg = error or "Unknown error"
                if generation:
                    langfuse_call(generation.update, output={"error": error_msg})
                    langfuse_call(generation.end)
                if trace:
                    langfuse_call(
                        set_trace_attributes,
                        trace,
                        output={"status": "failure", "error": error_msg},
                        session_id=session_id,
                    )
                    langfuse_call(trace.end)

            langfuse_call(langfuse.flush)
            return response, error

        return wrapper

    return decorator
