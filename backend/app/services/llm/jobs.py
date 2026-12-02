import base64
import copy
import json
import logging
import socket
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import httpx
from asgi_correlation_id import correlation_id
from fastapi import HTTPException
from celery.exceptions import SoftTimeLimitExceeded
from gevent import Timeout
from opentelemetry import trace
from sqlmodel import Session
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.core.telemetry.constants import (
    CALLBACK_STATUS,
    CALLBACK_URL,
    CORRELATION_ID,
    GEN_AI_PROVIDER_NAME,
    GEN_AI_REQUEST_MODEL,
    JOB_ID,
    TENANT_ORG_ID,
    TENANT_PROJECT_ID,
)
from app.celery.utils import start_llm_chain_job, start_llm_job
from app.core.db import engine
from app.core.providers import Provider
from app.core.retry import is_transient
from app.core.langfuse.langfuse import observe_llm_execution
from app.core.telemetry import (
    LogModuleEnum,
    set_gen_ai_request_attributes,
    set_gen_ai_response_attributes,
    flush_telemetry,
    log_context,
    record_llm_call_finished,
    record_llm_call_started,
    suppress_http_instrumentation,
)
from app.crud.config import ConfigCrud, ConfigVersionCrud
from app.crud.credentials import get_provider_credential
from app.crud.project import is_tracing_enabled
from app.crud.model_config import validate_blob_model_or_raise
from app.crud.jobs import JobCrud
from app.crud.llm import (
    create_llm_call,
    serialize_input,
    update_llm_call_input,
    update_llm_call_response,
    save_rephrase_guardrail_call,
)
from app.crud.llm_chain import create_llm_chain, update_llm_chain_status
from app.models import (
    JobStatus,
    JobType,
    JobUpdate,
    LLMCallRequest,
    LLMChainRequest,
    WebhookResourceTypeEnum,
)
from app.models.llm.request import (
    AudioInput,
    ChainStatus,
    ConfigBlob,
    ImageInput,
    KaapiDecisionCompletionConfig,
    KaapiSTTCompletionConfig,
    KaapiTextCompletionConfig,
    KaapiTTSCompletionConfig,
    LLMCallConfig,
    NativeCompletionConfig,
    PDFInput,
    QueryParams,
    TextContent,
    TextInput,
)
from app.core.cloud.storage import get_cloud_storage
from app.core.storage_utils import upload_audio_bytes_to_s3
from app.models.config.config import ConfigTag
from app.models.llm.constants import CompletionType, LlmAudioKindEnum, language_name
from app.models.llm.response import (
    AudioOutput,
    LLMCallResponse,
    LLMResponse,
    TextOutput,
    Usage,
)
from app.services.llm.chain.types import BlockResult, GuardrailOutcomeEnum
from app.services.llm.guardrails import apply_guardrails, summarize_validator_results
from app.services.llm.mappers import (
    resolve_default_audio_provider,
    transform_kaapi_config_to_native,
)
from app.services.llm.providers.registry import LLMProvider, get_llm_provider
from app.utils import (
    APIResponse,
    download_audio_bytes,
    get_webhook_secret,
    resolve_input,
    send_callback,
    validate_callback_url,
)

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)


def _set_traceability_attributes(
    span: trace.Span,
    *,
    job_id: UUID | str | None = None,
    llm_call_id: UUID | str | None = None,
    chain_id: UUID | str | None = None,
    trace_id: str | None = None,
    project_id: int | None = None,
    organization_id: int | None = None,
    task_id: str | None = None,
) -> None:
    if job_id is not None:
        span.set_attribute(JOB_ID, str(job_id))
    if llm_call_id is not None:
        span.set_attribute("llm.call_id", str(llm_call_id))
    if chain_id is not None:
        span.set_attribute("llm.chain_id", str(chain_id))
    if trace_id is not None:
        span.set_attribute(CORRELATION_ID, trace_id)
    if project_id is not None:
        span.set_attribute(TENANT_PROJECT_ID, str(project_id))
    if organization_id is not None:
        span.set_attribute(TENANT_ORG_ID, str(organization_id))
    if task_id is not None:
        span.set_attribute("celery.task_id", task_id)


def _execute_provider_call(
    *,
    func,
    completion_config: Any,
    query: QueryParams,
    credentials: dict | None,
    session_id: str | None,
    **kwargs: Any,
) -> tuple[Any, Any]:
    kwargs.pop("organization_id", None)
    kwargs.pop("project_id", None)
    kwargs.pop("telemetry_span", None)
    # decorated execution through langfuse
    decorated = observe_llm_execution(
        session_id=session_id,
        credentials=credentials,
    )(func)

    with suppress_http_instrumentation():
        return decorated(completion_config, query, **kwargs)


def check_config_tag_or_raise(
    db: Session, config: LLMCallConfig, project_id: int, tag: ConfigTag
) -> None:
    """Each endpoint runs only its own configs: /llm/call DEFAULT, /decision/call DECISION.
    Checked before the job is created so a mismatch is a 422, not a failed job."""
    if config.id is not None and config.version is not None:
        stored = ConfigCrud(session=db, project_id=project_id).exists_or_raise(
            config.id
        )
        if stored.tag != tag:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Config '{config.id}' has tag '{stored.tag.value}'; this endpoint "
                    f"runs only '{tag.value}' configs."
                ),
            )
        if tag == ConfigTag.DECISION:
            ConfigVersionCrud(
                session=db, config_id=config.id, project_id=project_id
            ).exists_or_raise(config.version)
        return

    if config.blob is None:
        return
    is_decision = config.blob.completion.type == CompletionType.DECISION
    if is_decision != (tag == ConfigTag.DECISION):
        raise HTTPException(
            status_code=422,
            detail=(
                "A decision config blob runs only on /decision/call."
                if is_decision
                else "/decision/call runs only decision config blobs."
            ),
        )


def start_job(
    db: Session,
    request: LLMCallRequest,
    project_id: int,
    organization_id: int,
    job_type: JobType = JobType.LLM_API,
    resource_type: WebhookResourceTypeEnum = WebhookResourceTypeEnum.LLM_CALL,
    config_tag: ConfigTag = ConfigTag.DEFAULT,
) -> UUID:
    """Create an LLM job and schedule Celery task; /decision/call passes its own job, webhook and config types."""
    check_config_tag_or_raise(db, request.config, project_id, config_tag)
    if not request.config.is_stored_config and request.config.blob:
        validate_blob_model_or_raise(db, request.config.blob)

    with log_context(
        tag="llm-call",
        lifecycle="llm.call.start_job",
        project_id=project_id,
        org_id=organization_id,
    ), tracer.start_as_current_span("llm.start_job") as span:
        trace_id = correlation_id.get() or "N/A"
        _set_traceability_attributes(
            span,
            project_id=project_id,
            organization_id=organization_id,
            trace_id=trace_id,
        )

        job_crud = JobCrud(session=db)
        job = job_crud.create(
            job_type=job_type, trace_id=trace_id, project_id=project_id
        )
        _set_traceability_attributes(span, job_id=job.id)

        logger.info(
            f"[start_job] Created job | job_id={job.id}, status={job.status}, project_id={project_id}"
        )

        task_kwargs = (
            {}
            if resource_type == WebhookResourceTypeEnum.LLM_CALL
            else {"resource_type": resource_type.value}
        )
        try:
            task_id = start_llm_job(
                project_id=project_id,
                job_id=str(job.id),
                trace_id=trace_id,
                request_data=request.model_dump(mode="json"),
                organization_id=organization_id,
                **task_kwargs,
            )
        except Exception as e:
            span.record_exception(e)
            span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
            logger.error(
                f"[start_job] Error starting Celery task: {str(e)} | job_id={job.id}, project_id={project_id}",
                exc_info=True,
            )
            job_update = JobUpdate(status=JobStatus.FAILED, error_message=str(e))
            job_crud.update(job_id=job.id, job_update=job_update)
            raise HTTPException(
                status_code=503, detail="Could not queue the LLM call. Retry shortly."
            )

        _set_traceability_attributes(span, task_id=str(task_id))
        logger.info(
            f"[start_job] Job scheduled for LLM call | job_id={job.id}, project_id={project_id}, task_id={task_id}"
        )
        return job.id


def start_chain_job(
    db: Session, request: LLMChainRequest, project_id: int, organization_id: int
) -> UUID:
    """Create an LLM Chain job and schedule Celery task."""
    for block in request.blocks:
        if not block.config.is_stored_config and block.config.blob:
            validate_blob_model_or_raise(db, block.config.blob)

    trace_id = correlation_id.get() or "N/A"
    job_crud = JobCrud(session=db)
    job = job_crud.create(
        job_type=JobType.LLM_CHAIN, trace_id=trace_id, project_id=project_id
    )

    with log_context(
        tag="llm-chain",
        module=LogModuleEnum.LLM_CHAIN,
        lifecycle="llm.chain.start_job",
        job_id=job.id,
        project_id=project_id,
        org_id=organization_id,
    ), tracer.start_as_current_span("llm.chain.start_job") as span:
        _set_traceability_attributes(
            span,
            job_id=job.id,
            trace_id=trace_id,
            project_id=project_id,
            organization_id=organization_id,
        )
        logger.info(
            f"[start_chain_job] Created job | job_id={job.id}, status={job.status}, project_id={project_id}"
        )

        try:
            task_id = start_llm_chain_job(
                project_id=project_id,
                job_id=str(job.id),
                trace_id=trace_id,
                request_data=request.model_dump(mode="json"),
                organization_id=organization_id,
            )
        except Exception as e:
            span.record_exception(e)
            span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
            logger.error(
                f"[start_chain_job] Error starting Celery task: {str(e)} | job_id={job.id}, project_id={project_id}",
                exc_info=True,
            )
            job_update = JobUpdate(status=JobStatus.FAILED, error_message=str(e))
            job_crud.update(job_id=job.id, job_update=job_update)
            raise HTTPException(
                status_code=503,
                detail="Could not queue the LLM chain job. Retry shortly.",
            )

        _set_traceability_attributes(span, task_id=str(task_id))
        logger.info(
            f"[start_chain_job] Job scheduled for LLM chain job | job_id={job.id}, project_id={project_id}, task_id={task_id}"
        )
        return job.id


def handle_job_error(
    job_id: UUID,
    callback_url: str | None,
    callback_response: APIResponse,
    organization_id: int | None = None,
    project_id: int | None = None,
    chain_id: UUID | None = None,
    request_metadata: dict[str, Any] | None = None,
    resource_type: WebhookResourceTypeEnum = WebhookResourceTypeEnum.LLM_CALL,
) -> dict:
    """Handle job failure uniformly — send callback and update DB."""
    with Session(engine) as session:
        JobCrud(session=session).update(
            job_id=job_id,
            job_update=JobUpdate(
                status=JobStatus.FAILED,
                error_message=callback_response.error,
            ),
        )
        if chain_id:
            try:
                update_llm_chain_status(
                    session,
                    chain_id=chain_id,
                    status=ChainStatus.FAILED,
                    error=callback_response.error,
                )
            except Exception as update_err:
                logger.error(
                    f"[handle_job_error] Failed to update chain status: {update_err} | "
                    f"chain_id={chain_id}",
                    exc_info=True,
                )

    if callback_url:
        webhook_secret = get_webhook_secret(project_id, organization_id)
        with tracer.start_as_current_span("llm.send_callback") as cb_span:
            cb_span.set_attribute(CALLBACK_URL, callback_url)
            cb_span.set_attribute(CALLBACK_STATUS, "failure")
            _set_traceability_attributes(
                cb_span,
                job_id=job_id,
                trace_id=correlation_id.get(),
                project_id=project_id,
                organization_id=organization_id,
            )
            send_callback(
                callback_url=callback_url,
                data=callback_response.model_dump(),
                webhook_secret=webhook_secret,
                resource_type=resource_type,
                resource_id=str(job_id),
                project_id=project_id,
                organization_id=organization_id,
                request_metadata=request_metadata,
            )

    return callback_response.model_dump()


@contextmanager
def resolved_input_context(
    query_input: TextInput | AudioInput | ImageInput | PDFInput | list,
):
    """Resolve query input. Audio inputs return AudioRef (in-memory);
    providers materialize a temp file via ``audio_ref.to_path()`` only if
    their SDK needs one, and clean it up themselves.
    """
    resolved_input, error = resolve_input(query_input)
    if error:
        raise ValueError(error)
    yield resolved_input


def resolve_config_blob(
    config_crud: ConfigVersionCrud, config: LLMCallConfig
) -> tuple[ConfigBlob | None, str | None]:
    """Fetch and parse stored config version into ConfigBlob.

    Returns:
        (config_blob, error_message)
        - config_blob: ConfigBlob if successful, else None
        - error_message: human-safe error string if an error occurs, else None
    """
    try:
        config_version = config_crud.exists_or_raise(version_number=config.version)
    except HTTPException as e:
        return None, f"Failed to retrieve stored configuration: {e.detail}"
    except Exception:
        logger.error(
            f"[resolve_config_blob] Unexpected error retrieving config version | "
            f"config_id={config.id}, version={config.version}",
            exc_info=True,
        )
        return None, "Unexpected error occurred while retrieving stored configuration"

    try:
        blob = ConfigBlob(**config_version.config_blob)
    except (TypeError, ValueError) as e:
        return None, f"Stored configuration blob is invalid: {str(e)}"
    except Exception:
        logger.error(
            f"[resolve_config_blob] Unexpected error parsing config blob | "
            f"config_id={config.id}, version={config.version}",
            exc_info=True,
        )
        return None, "Unexpected error occurred while parsing stored configuration"

    try:
        validate_blob_model_or_raise(config_crud.session, blob)
    except HTTPException as e:
        return None, e.detail

    return blob, None


@dataclass
class GuardrailResult:
    error: str | None = None
    direct_response: str | None = None
    metadata: dict[str, Any] | None = None
    outcome: GuardrailOutcomeEnum | None = None


def apply_input_guardrails(
    *,
    config_blob: ConfigBlob | None,
    query: QueryParams,
    job_id: UUID,
    project_id: int,
    organization_id: int,
    include_guardrail_metadata: bool = False,
) -> GuardrailResult:
    """Apply input guardrails from a config_blob. Shared with llm-call and llm-chain.

    Rewrites `query` in place with the guardrail-safe text.
    """
    if not config_blob or not config_blob.input_guardrails:
        return GuardrailResult()

    if not isinstance(query.input, TextInput):
        logger.info(
            f"[apply_input_guardrails] Skipping for non-text input. "
            f"job_id={job_id}, "
            f"input_type={getattr(query.input, 'type', type(query.input).__name__)}"
        )
        return GuardrailResult()

    original_input_text = query.input.content.value
    outcome = apply_guardrails(
        text=original_input_text,
        validators=config_blob.input_guardrails,
        job_id=job_id,
        project_id=project_id,
        organization_id=organization_id,
    )
    metadata = None
    # outocome.applied if true i.e guarrails not bypassed.
    if outcome.applied and include_guardrail_metadata:
        metadata = {
            "input_guardrail": {
                "input_from_user": original_input_text,
                "input_to_llm": outcome.safe_text,
                "validators": summarize_validator_results(outcome),
            }
        }

    if outcome.error is not None:
        return GuardrailResult(
            error=outcome.error,
            metadata=metadata,
            outcome=GuardrailOutcomeEnum.BLOCKED if outcome.blocked else None,
        )

    if outcome.rephrase_needed:
        logger.info(
            f"[apply_input_guardrails] rephrase_needed=True, returning safe_text directly | job_id={job_id}"
        )
        return GuardrailResult(
            direct_response=outcome.safe_text,
            metadata=metadata,
            outcome=GuardrailOutcomeEnum.REPHRASED,
        )

    # No-op paths (no validators, bypassed) leave the query untouched.
    if outcome.applied and outcome.safe_text is not None:
        if not outcome.safe_text.strip():
            logger.warning(
                f"[apply_input_guardrails] Guardrails reduced input to empty text; "
                f"blocking request | job_id={job_id}"
            )
            return GuardrailResult(
                error="Input guardrails rejected the request and left no usable content.",
                metadata=metadata,
                outcome=GuardrailOutcomeEnum.BLOCKED,
            )
        query.input.content.value = outcome.safe_text
    return GuardrailResult(metadata=metadata)


def apply_output_guardrails(
    *,
    config_blob: ConfigBlob | None,
    result: BlockResult,
    job_id: UUID,
    project_id: int,
    organization_id: int,
    input_text: str | None = None,
    include_guardrail_metadata: bool = False,
) -> GuardrailResult:
    """Apply output guardrails from a config_blob. Shared by /llm/call and /llm/chain.

    Rewrites `result` in place with the guardrail-safe output and metadata.
    """
    if not config_blob or not config_blob.output_guardrails:
        return GuardrailResult()

    if not isinstance(result.response.response.output, TextOutput):
        logger.info(
            f"[apply_output_guardrails] Skipping for non-text output. "
            f"job_id={job_id}, "
            f"output_type={getattr(result.response.response.output, 'type', type(result.response.response.output).__name__)}"
        )
        return GuardrailResult()

    original_output_text = result.response.response.output.content.value
    outcome = apply_guardrails(
        text=input_text or "",
        validators=config_blob.output_guardrails,
        job_id=job_id,
        project_id=project_id,
        organization_id=organization_id,
        output_text=original_output_text,
    )

    if outcome.applied and include_guardrail_metadata:
        existing_metadata = result.metadata or {}
        existing_metadata["output_guardrail"] = {
            "output_from_llm": original_output_text,
            "output_to_user": outcome.safe_text,
            "validators": summarize_validator_results(outcome),
        }
        result.metadata = existing_metadata

    if outcome.error is not None:
        return GuardrailResult(
            error=outcome.error,
            outcome=GuardrailOutcomeEnum.BLOCKED if outcome.blocked else None,
        )

    if outcome.applied and outcome.safe_text is not None:
        if not outcome.safe_text.strip():
            logger.warning(
                f"[apply_output_guardrails] Guardrails reduced output to empty text; "
                f"blocking response | job_id={job_id}"
            )
            return GuardrailResult(
                error="Output guardrails rejected the response and left no usable content.",
                outcome=GuardrailOutcomeEnum.BLOCKED,
            )
        result.response.response.output.content.value = outcome.safe_text
    return GuardrailResult()


def persist_output_guardrail_result(
    *,
    llm_call_id: UUID | None,
    content: dict[str, Any] | None,
    metadata: dict[str, Any] | None,
) -> None:
    """Re-persists content/metadata onto the already-created LlmCall row
    after output guardrails run. Uses its own session since the caller's
    session may already be closed by this point."""
    if not llm_call_id:
        return
    if content is None and metadata is None:
        return
    try:
        with Session(engine) as session:
            update_llm_call_response(
                session, llm_call_id=llm_call_id, content=content, metadata=metadata
            )
    except Exception as e:
        logger.error(
            f"[persist_output_guardrail_result] Failed to persist guardrail "
            f"result: {e} | llm_call_id={llm_call_id}",
            exc_info=True,
        )


DETECTED_LANGUAGE_FALLBACK = "en-IN"
_TTS_LANGUAGE_KEYS = ("target_language_code", "language_code")


def _substitute_detected_language_marker(
    params: dict,
    detected_language: str | None,
    job_id: UUID,
) -> None:
    """Replace the `{{detected}}` sentinel in TTS language params.

    Used by /llm/chain/sts to propagate the STT-detected language to TTS.
    Falls back to en-IN when STT didn't yield a language.
    """
    for key in _TTS_LANGUAGE_KEYS:
        if params.get(key) != "{{detected}}":
            continue
        if detected_language:
            params[key] = detected_language
            logger.info(
                f"[_substitute_detected_language_marker] Using detected language for TTS: "
                f"{detected_language} | job_id={job_id}"
            )
        else:
            params[key] = DETECTED_LANGUAGE_FALLBACK
            logger.warning(
                f"[_substitute_detected_language_marker] No language detected, falling back "
                f"to {DETECTED_LANGUAGE_FALLBACK} for TTS | job_id={job_id}"
            )


def _apply_reply_language(
    config_blob: ConfigBlob, reply_language: str, job_id: UUID
) -> ConfigBlob:
    """Tell a text step to reply in `reply_language`, or use it as an unset TTS language."""
    completion = config_blob.completion
    line = f"Always reply in {language_name(reply_language)}, in its native script."
    if isinstance(completion, KaapiTextCompletionConfig):
        existing = completion.params.instructions
        instructions = f"{existing}\n\n{line}" if existing else line
        params = completion.params.model_copy(update={"instructions": instructions})
    elif (
        isinstance(completion, NativeCompletionConfig)
        and completion.type == CompletionType.TEXT
    ):
        # Anthropic's Messages API takes the system prompt as `system`; the other native text APIs read `instructions`.
        key = (
            "system"
            if completion.provider == LLMProvider.ANTHROPIC_NATIVE
            else "instructions"
        )
        existing = completion.params.get(key)
        if isinstance(existing, list):
            # Anthropic also accepts `system` as a list of content blocks.
            value = [*existing, {"type": "text", "text": line}]
        else:
            value = f"{existing}\n\n{line}" if existing else line
        params = {**completion.params, key: value}
    elif (
        isinstance(completion, KaapiTTSCompletionConfig)
        and completion.params.language is None
    ):
        params = completion.params.model_copy(update={"language": reply_language})
    else:
        return config_blob
    logger.info(
        f"[_apply_reply_language] Applying reply language {reply_language} to "
        f"{completion.type} step | job_id={job_id}"
    )
    return config_blob.model_copy(
        update={"completion": completion.model_copy(update={"params": params})}
    )


_LLM_OPERATION = "chat"


@dataclass
class _CallContext:
    """Identifiers shared by every span, metric and row of one `execute_llm_call`.

    Owns the `record_call` switch, so a span or metric added later through
    `ctx` cannot leak evaluation traffic into production telemetry.
    """

    job_id: UUID
    project_id: int
    organization_id: int
    chain_id: UUID | None
    trace_id: str | None
    record_call: bool
    llm_call_id: UUID | None = None
    started_at: float = 0.0

    @contextmanager
    def span(self, name: str) -> Iterator[trace.Span]:
        span_tracer = tracer if self.record_call else trace.NoOpTracer()
        with span_tracer.start_as_current_span(name) as span:
            _set_traceability_attributes(
                span,
                job_id=self.job_id,
                llm_call_id=self.llm_call_id,
                chain_id=self.chain_id,
                trace_id=self.trace_id,
                project_id=self.project_id,
                organization_id=self.organization_id,
            )
            yield span

    def metrics_started(self, *, provider: str, model: str) -> None:
        self.started_at = time.perf_counter()
        if self.record_call:
            record_llm_call_started(
                provider=provider,
                model=model,
                operation=_LLM_OPERATION,
                organization_id=self.organization_id,
                project_id=self.project_id,
            )

    def metrics_finished(
        self,
        *,
        provider: str,
        model: str,
        usage: Usage | None = None,
    ) -> None:
        """`usage=None` records the call as failed."""
        if not self.record_call:
            return
        record_llm_call_finished(
            provider=provider,
            model=model,
            operation=_LLM_OPERATION,
            duration_ms=(time.perf_counter() - self.started_at) * 1000,
            input_tokens=usage.input_tokens if usage else None,
            output_tokens=usage.output_tokens if usage else None,
            total_tokens=usage.total_tokens if usage else None,
            error=usage is None,
            organization_id=self.organization_id,
            project_id=self.project_id,
        )


def _load_config_blob(
    session: Session, config: LLMCallConfig, ctx: _CallContext
) -> tuple[ConfigBlob | None, str | None]:
    """Resolve a stored or ad-hoc config, filling in the default audio provider."""
    with ctx.span("llm.resolve_config") as cfg_span:
        cfg_span.set_attribute("llm.config.is_stored", config.is_stored_config)
        if config.is_stored_config:
            cfg_span.set_attribute("llm.config.id", str(config.id))
            cfg_span.set_attribute("llm.config.version", str(config.version))
            config_crud = ConfigVersionCrud(
                session=session, project_id=ctx.project_id, config_id=config.id
            )
            config_blob, error = resolve_config_blob(config_crud, config)
            if error:
                cfg_span.set_status(trace.Status(trace.StatusCode.ERROR, error))
                return None, error
        else:
            config_blob = config.blob
            try:
                validate_blob_model_or_raise(session, config_blob)
            except HTTPException as e:
                cfg_span.set_status(trace.Status(trace.StatusCode.ERROR, e.detail))
                return None, e.detail

    completion_config = config_blob.completion
    if (
        isinstance(
            completion_config,
            (KaapiSTTCompletionConfig, KaapiTTSCompletionConfig),
        )
        and completion_config.provider is None
    ):
        completion_config.provider = resolve_default_audio_provider(
            session=session,
            project_id=ctx.project_id,
            organization_id=ctx.organization_id,
        )
    return config_blob, None


def _rephrase_result(
    session: Session,
    *,
    input_guardrail: GuardrailResult,
    config: LLMCallConfig,
    config_blob: ConfigBlob,
    query: QueryParams,
    request_metadata: dict | None,
    original_input_value: str | None,
    ctx: _CallContext,
) -> BlockResult:
    """Answer with the input guardrail's safe text without calling the LLM."""
    # Runs before the Kaapi->native transform, so params may be
    # a typed model (Kaapi/proxy variants) rather than a dict.
    completion_params = config_blob.completion.params
    guardrail_model = (
        completion_params.get("model")
        if isinstance(completion_params, dict)
        else getattr(completion_params, "model", None)
    )
    guardrail_usage = Usage(input_tokens=0, output_tokens=0, total_tokens=0)
    llm_response = LLMCallResponse(
        response=LLMResponse(
            provider_response_id=str(ctx.job_id),
            provider=str(config_blob.completion.provider),
            model=str(guardrail_model or ""),
            output=TextOutput(
                content=TextContent(value=input_guardrail.direct_response)
            ),
        ),
        usage=guardrail_usage,
    )
    if original_input_value is not None:
        query.input.content.value = original_input_value
    if ctx.record_call:
        ctx.llm_call_id = save_rephrase_guardrail_call(
            session=session,
            query=query,
            config=config,
            request_metadata=request_metadata,
            config_blob=config_blob,
            guardrail_direct_response=input_guardrail.direct_response,
            job_id=ctx.job_id,
            project_id=ctx.project_id,
            organization_id=ctx.organization_id,
            chain_id=ctx.chain_id,
        )
    return BlockResult(
        response=llm_response,
        usage=guardrail_usage,
        metadata=request_metadata,
        llm_call_id=ctx.llm_call_id,
        guardrail_outcome=input_guardrail.outcome,
    )


def _create_call_record(
    session: Session,
    *,
    query: QueryParams,
    config: LLMCallConfig,
    request_metadata: dict | None,
    resolved_config: ConfigBlob,
    original_provider: str,
    ctx: _CallContext,
) -> None:
    """Write the `LlmCall` row and keep its id on `ctx`. Raises on DB failure."""
    if not ctx.record_call:
        return
    llm_call = create_llm_call(
        session,
        request=LLMCallRequest(
            query=query, config=config, request_metadata=request_metadata
        ),
        job_id=ctx.job_id,
        project_id=ctx.project_id,
        organization_id=ctx.organization_id,
        resolved_config=resolved_config,
        original_provider=original_provider,
        chain_id=ctx.chain_id,
        metadata=request_metadata,
    )
    ctx.llm_call_id = llm_call.id


def _run_input_guardrails(
    session: Session,
    *,
    config: LLMCallConfig,
    config_blob: ConfigBlob,
    query: QueryParams,
    request_metadata: dict | None,
    original_input_value: str | None,
    include_guardrail_metadata: bool,
    ctx: _CallContext,
) -> tuple[dict | None, BlockResult | None]:
    """Apply input guardrails to `query` in place.

    Returns the merged `request_metadata` and a `BlockResult` when the call
    ends here (rephrased or blocked), else None.
    """
    with ctx.span("llm.guardrails.input") as guard_span:
        input_guardrail = apply_input_guardrails(
            config_blob=config_blob,
            query=query,
            job_id=ctx.job_id,
            project_id=ctx.project_id,
            organization_id=ctx.organization_id,
            include_guardrail_metadata=include_guardrail_metadata,
        )
        if input_guardrail.metadata:
            if request_metadata is None:
                request_metadata = {}
            request_metadata.update(input_guardrail.metadata)
        if input_guardrail.direct_response is not None:
            return request_metadata, _rephrase_result(
                session,
                input_guardrail=input_guardrail,
                config=config,
                config_blob=config_blob,
                query=query,
                request_metadata=request_metadata,
                original_input_value=original_input_value,
                ctx=ctx,
            )
        if input_guardrail.error:
            guard_span.set_status(
                trace.Status(trace.StatusCode.ERROR, input_guardrail.error)
            )
            return request_metadata, BlockResult(
                error=input_guardrail.error,
                guardrail_outcome=input_guardrail.outcome,
            )
    return request_metadata, None


def _run_output_guardrails(
    result: BlockResult,
    *,
    config_blob: ConfigBlob,
    original_input_value: str | None,
    include_guardrail_metadata: bool,
    ctx: _CallContext,
) -> BlockResult:
    """Apply output guardrails to a provider or proxy result and persist the outcome."""
    with ctx.span("llm.guardrails.output") as out_guard_span:
        output_guardrail = apply_output_guardrails(
            config_blob=config_blob,
            result=result,
            job_id=ctx.job_id,
            project_id=ctx.project_id,
            organization_id=ctx.organization_id,
            input_text=original_input_value,
            include_guardrail_metadata=include_guardrail_metadata,
        )
        if output_guardrail.error:
            out_guard_span.set_status(
                trace.Status(trace.StatusCode.ERROR, output_guardrail.error)
            )
            # The provider already billed these tokens; keep them on the result.
            return BlockResult(
                error=output_guardrail.error,
                llm_call_id=ctx.llm_call_id,
                usage=result.usage,
                guardrail_outcome=output_guardrail.outcome,
            )
        if config_blob.output_guardrails:
            output = result.response.response.output
            persist_output_guardrail_result(
                llm_call_id=ctx.llm_call_id,
                content=output.model_dump() if isinstance(output, TextOutput) else None,
                metadata=result.metadata,
            )
    return result


# ReadTimeout isn't retried: the proxy may already have run (and billed) the call.
@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(max=10),
    retry=retry_if_exception(is_transient),
    reraise=True,
)
def _post_to_proxy(url: str, api_key: str, input_text: str) -> dict:
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(
            url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            json={"input": input_text},
        )
        resp.raise_for_status()
        return resp.json()


def _execute_proxy_call(
    session: Session,
    *,
    config: LLMCallConfig,
    config_blob: ConfigBlob,
    query: QueryParams,
    request_metadata: dict | None,
    original_input_value: str | None,
    include_guardrail_metadata: bool,
    ctx: _CallContext,
) -> BlockResult:
    """Forward the query to the project's own LLM endpoint instead of a provider."""
    if not isinstance(query.input, TextInput):
        return BlockResult(error="Proxy completion only supports text input")
    client_llm_url = str(config_blob.completion.params.client_llm_url)
    if not client_llm_url:
        return BlockResult(error="Proxy config missing client_llm_url")
    try:
        validate_callback_url(client_llm_url)
    except ValueError as e:
        if isinstance(e.__cause__, socket.gaierror):
            logger.warning(
                f"[_execute_proxy_call] DNS resolution failed during proxy "
                f"SSRF check; allowing request to proceed | "
                f"url={client_llm_url}, err={e}"
            )
        else:
            logger.warning(
                f"[_execute_proxy_call] Proxy URL rejected by SSRF guard | "
                f"url={client_llm_url}, err={e}"
            )
            return BlockResult(error=f"[KAAPI] Proxy URL rejected: {str(e)}")

    creds = get_provider_credential(
        session=session,
        org_id=ctx.organization_id,
        project_id=ctx.project_id,
        provider=Provider.PROXY.value,
    )
    if not creds or not creds.get("api_key"):
        return BlockResult(error="Proxy credentials not registered for project")

    try:
        _create_call_record(
            session,
            query=query,
            config=config,
            request_metadata=request_metadata,
            resolved_config=config_blob,
            original_provider=Provider.PROXY.value,
            ctx=ctx,
        )
    except Exception as e:
        logger.error(
            f"[_execute_proxy_call] Failed to create proxy LLM call record: {e} | job_id={ctx.job_id}",
            exc_info=True,
        )
        return BlockResult(error=f"Failed to create LLM call record: {str(e)}")

    # End the read transaction so no pooled connection sits idle during the proxy
    # request and its retry backoff; nothing is pending, so this only releases it.
    session.commit()

    ctx.metrics_started(provider=Provider.PROXY.value, model="")
    proxy_data: dict | None = None

    with ctx.span("llm.proxy.execute") as proxy_span:
        proxy_span.set_attribute(GEN_AI_PROVIDER_NAME, Provider.PROXY.value)
        proxy_span.set_attribute("llm.proxy.url", client_llm_url)

        try:
            with suppress_http_instrumentation():
                proxy_data = _post_to_proxy(
                    client_llm_url, creds["api_key"], query.input.content.value
                )
        except httpx.HTTPError as e:
            proxy_span.record_exception(e)
            proxy_span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
            ctx.metrics_finished(provider=Provider.PROXY.value, model="")
            logger.error(
                f"[_execute_proxy_call] Proxy call failed: {e} | job_id={ctx.job_id}, url={client_llm_url}",
                exc_info=True,
            )
            return BlockResult(
                error=f"Proxy call failed: {str(e)}",
                llm_call_id=ctx.llm_call_id,
                # Transient failures were already retried; don't stack fast-eval retries.
                retryable=not is_transient(e),
            )

    try:
        proxy_output_text = proxy_data["output"][0]["content"][0]["text"]
    except (KeyError, IndexError, TypeError) as e:
        logger.error(
            f"[_execute_proxy_call] Malformed proxy response: {e} | job_id={ctx.job_id}",
            exc_info=True,
        )
        return BlockResult(
            error="Proxy returned an unexpected response structure",
            llm_call_id=ctx.llm_call_id,
        )
    proxy_model = str(proxy_data.get("model") or "")
    provider_response_id = str(proxy_data.get("id") or ctx.job_id)
    raw_usage = proxy_data.get("usage") or {}
    proxy_usage = Usage(
        input_tokens=int(raw_usage.get("input_tokens") or 0),
        output_tokens=int(raw_usage.get("output_tokens") or 0),
        total_tokens=int(raw_usage.get("total_tokens") or 0),
    )

    proxy_response = LLMCallResponse(
        response=LLMResponse(
            provider_response_id=provider_response_id,
            provider=Provider.PROXY.value,
            model=proxy_model,
            output=TextOutput(content=TextContent(value=proxy_output_text)),
        ),
        usage=proxy_usage,
    )

    _update_call_record(
        proxy_response, proxy_response.response.output.model_dump(), ctx
    )
    ctx.metrics_finished(
        provider=Provider.PROXY.value,
        model=proxy_model,
        usage=proxy_usage,
    )

    return _run_output_guardrails(
        BlockResult(
            response=proxy_response,
            llm_call_id=ctx.llm_call_id,
            usage=proxy_usage,
            metadata=request_metadata,
        ),
        config_blob=config_blob,
        original_input_value=original_input_value,
        include_guardrail_metadata=include_guardrail_metadata,
        ctx=ctx,
    )


def _to_native_config(
    session: Session,
    *,
    config_blob: ConfigBlob,
    request_metadata: dict | None,
    include_provider_raw_response: bool,
    detected_language: str | None,
    job_id: UUID,
) -> tuple[ConfigBlob, dict | None]:
    """Translate a Kaapi completion config into the provider's native params.

    Returns the resolved blob and `request_metadata` with any transform warnings.
    """
    completion_config = config_blob.completion
    if isinstance(
        completion_config,
        (
            KaapiTextCompletionConfig,
            KaapiSTTCompletionConfig,
            KaapiTTSCompletionConfig,
            KaapiDecisionCompletionConfig,
        ),
    ):
        completion_config, warnings = transform_kaapi_config_to_native(
            session=session,
            kaapi_config=completion_config,
            # Hits only come via the raw response; skip unless requested.
            include_file_search_results=include_provider_raw_response,
        )
        existing = request_metadata or {}
        existing_warnings = list(existing.get("warnings") or [])
        request_metadata = {
            **existing,
            "warnings": existing_warnings + list(warnings),
        }

    if (
        isinstance(completion_config, NativeCompletionConfig)
        and completion_config.type == "tts"
    ):
        _substitute_detected_language_marker(
            completion_config.params, detected_language, job_id
        )

    resolved_config_blob = ConfigBlob(
        completion=completion_config,
        prompt_template=config_blob.prompt_template,
        input_guardrails=config_blob.input_guardrails,
        output_guardrails=config_blob.output_guardrails,
    )
    return resolved_config_blob, request_metadata


def _upload_stt_input(session: Session, query: QueryParams, ctx: _CallContext) -> None:
    """Upload STT input audio to S3 and overwrite `llm_call.input` with the URI.

    Failures are non-fatal: the job proceeds and the provider still gets the original input.
    """
    if not (
        isinstance(query.input, AudioInput)
        and query.input.content.format in ("base64", "url")
        and ctx.llm_call_id
    ):
        return
    try:
        if query.input.content.format == "url":
            stt_bytes, dl_error = download_audio_bytes(query.input.content.value)
            if dl_error or not stt_bytes:
                raise ValueError(dl_error or "Empty audio bytes from URL")
            # Rewrite to base64 in-place so the provider resolve path
            # reuses these bytes instead of issuing a second HTTP download.
            query.input.content.value = base64.b64encode(stt_bytes).decode()
            query.input.content.format = "base64"
        else:
            stt_bytes = base64.b64decode(query.input.content.value)

        storage = get_cloud_storage(session, ctx.project_id)
        s3_url = upload_audio_bytes_to_s3(
            storage,
            stt_bytes,
            ctx.llm_call_id,
            query.input.content.mime_type,
            LlmAudioKindEnum.STT,
        )
        if s3_url:
            stt_input_record = json.dumps(
                {
                    "type": "audio",
                    "format": "uri",
                    "mime_type": query.input.content.mime_type,
                    "size_bytes": len(stt_bytes),
                    "uri": s3_url,
                }
            )
            update_llm_call_input(session, ctx.llm_call_id, stt_input_record)
            logger.info(
                f"[_upload_stt_input] STT audio uploaded to S3 | llm_call_id={ctx.llm_call_id}"
            )
        else:
            logger.warning(
                f"[_upload_stt_input] STT S3 upload failed | llm_call_id={ctx.llm_call_id}"
            )
    except Exception as e:
        logger.warning(
            f"[_upload_stt_input] STT S3 upload error, continuing: {e} | llm_call_id={ctx.llm_call_id}",
            exc_info=True,
        )


def _upload_tts_output(output: AudioOutput, ctx: _CallContext) -> dict | None:
    """Upload base64 TTS audio to S3. Returns the URI-form row content, or None to keep base64."""
    try:
        with Session(engine) as s3_session:
            storage = get_cloud_storage(s3_session, ctx.project_id)
        tts_bytes = base64.b64decode(output.content.value)
        s3_url = upload_audio_bytes_to_s3(
            storage,
            tts_bytes,
            ctx.llm_call_id,
            output.content.mime_type,
            LlmAudioKindEnum.TTS,
        )
        if s3_url:
            output.content.uri = s3_url
            logger.info(
                f"[_upload_tts_output] TTS audio uploaded to S3 | llm_call_id={ctx.llm_call_id}"
            )
            return {
                "type": "audio",
                "content": {
                    "format": "uri",
                    "value": s3_url,
                    "mime_type": output.content.mime_type,
                },
            }
        logger.warning(
            f"[_upload_tts_output] TTS S3 upload failed, keeping base64 | llm_call_id={ctx.llm_call_id}"
        )
    except Exception as e:
        logger.warning(
            f"[_upload_tts_output] TTS S3 upload error, keeping base64: {e} | llm_call_id={ctx.llm_call_id}",
            exc_info=True,
        )
    return None


def _update_call_record(
    response: LLMCallResponse, db_content: dict | None, ctx: _CallContext
) -> None:
    """Write the provider response onto the `LlmCall` row. Failures are logged, not raised."""
    if not ctx.llm_call_id:
        return
    with Session(engine) as session, ctx.span("llm.update_call_record") as update_span:
        try:
            update_llm_call_response(
                session,
                llm_call_id=ctx.llm_call_id,
                provider_response_id=response.response.provider_response_id,
                content=db_content,
                usage=response.usage.model_dump(),
                conversation_id=response.response.conversation_id,
            )
        except Exception as e:
            update_span.record_exception(e)
            update_span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
            logger.error(
                f"[_update_call_record] Failed to update LLM call record: {e} | "
                f"llm_call_id={ctx.llm_call_id}",
                exc_info=True,
            )


def execute_llm_call(
    *,
    config: LLMCallConfig,
    query: QueryParams,
    job_id: UUID,
    project_id: int,
    organization_id: int,
    request_metadata: dict | None,
    langfuse_credentials: dict | None,
    include_provider_raw_response: bool = False,
    include_guardrail_metadata: bool = False,
    chain_id: UUID | None = None,
    detected_language: str | None = None,
    reply_language: str | None = None,
    record_call: bool = True,
) -> BlockResult:
    """Execute a single LLM call. Shared by /llm/call and /llm/chain.

    Returns BlockResult with response + usage on success, or error on failure.

    Args:
        detected_language: Language code detected by STT (used to replace {{detected}} marker in TTS)
        reply_language: BCP-47 tag the reply should be in; appended as an instruction to
            text configs and used as the TTS language when none is set
        record_call: When False the call is not production traffic — no `LlmCall`
            row is written, no AI spans are emitted and no LLM metrics are
            recorded. Used by evaluation runs.
    """
    ctx = _CallContext(
        job_id=job_id,
        project_id=project_id,
        organization_id=organization_id,
        chain_id=chain_id,
        trace_id=correlation_id.get(),
        record_call=record_call,
    )

    try:
        with Session(engine) as session:
            config_blob, error = _load_config_blob(session, config, ctx)
            if error:
                return BlockResult(error=error)
            if reply_language and config_blob is not None:
                config_blob = _apply_reply_language(config_blob, reply_language, job_id)

            original_input_value = (
                query.input.content.value
                if isinstance(query.input, TextInput)
                else None
            )

            if config_blob.prompt_template and isinstance(query.input, TextInput):
                template = config_blob.prompt_template.template
                interpolated = template.replace("{{input}}", query.input.content.value)
                query.input.content.value = interpolated

            if (
                isinstance(query.input, TextInput)
                and not query.input.content.value.strip()
            ):
                logger.warning(
                    f"[execute_llm_call] Text input is empty after template interpolation | job_id={job_id}"
                )
                return BlockResult(error="Text input must not be empty.")

            request_metadata, guardrail_result = _run_input_guardrails(
                session,
                config=config,
                config_blob=config_blob,
                query=query,
                request_metadata=request_metadata,
                original_input_value=original_input_value,
                include_guardrail_metadata=include_guardrail_metadata,
                ctx=ctx,
            )
            if guardrail_result is not None:
                return guardrail_result

            if config_blob.completion.type == Provider.PROXY.value:
                return _execute_proxy_call(
                    session,
                    config=config,
                    config_blob=config_blob,
                    query=query,
                    request_metadata=request_metadata,
                    original_input_value=original_input_value,
                    include_guardrail_metadata=include_guardrail_metadata,
                    ctx=ctx,
                )

            original_provider = config_blob.completion.provider
            resolved_config_blob, request_metadata = _to_native_config(
                session,
                config_blob=config_blob,
                request_metadata=request_metadata,
                include_provider_raw_response=include_provider_raw_response,
                detected_language=detected_language,
                job_id=job_id,
            )
            completion_config = resolved_config_blob.completion
            model_name = str(completion_config.params.get("model") or "")

            with ctx.span("llm.create_call_record") as create_span:
                create_span.set_attribute(
                    GEN_AI_PROVIDER_NAME, str(completion_config.provider)
                )
                if model_name:
                    create_span.set_attribute(GEN_AI_REQUEST_MODEL, model_name)
                try:
                    _create_call_record(
                        session,
                        query=query,
                        config=config,
                        request_metadata=request_metadata,
                        resolved_config=resolved_config_blob,
                        original_provider=original_provider,
                        ctx=ctx,
                    )
                except Exception as e:
                    create_span.record_exception(e)
                    create_span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
                    logger.error(
                        f"[execute_llm_call] Failed to create LLM call record: {e} | job_id={job_id}",
                        exc_info=True,
                    )
                    return BlockResult(
                        error=f"Failed to create LLM call record: {str(e)}"
                    )
                if ctx.llm_call_id:
                    _set_traceability_attributes(
                        create_span, llm_call_id=ctx.llm_call_id
                    )
                    logger.info(
                        f"[execute_llm_call] Created LLM call record | "
                        f"llm_call_id={ctx.llm_call_id}, job_id={job_id}"
                    )

            _upload_stt_input(session, query, ctx)

            # thirdparty llm_call begins, client init thru llm/registry.py
            try:
                provider_instance = get_llm_provider(
                    session=session,
                    provider_type=completion_config.provider,
                    project_id=project_id,
                    organization_id=organization_id,
                )
            except ValueError as ve:
                return BlockResult(error=str(ve), llm_call_id=ctx.llm_call_id)

        conversation_id = (query.conversation and query.conversation.id) or None

        provider_name = str(completion_config.provider)
        completion_type = str(completion_config.type or "")
        ctx.metrics_started(provider=provider_name, model=model_name)

        ai_span_name = f"chat {model_name}" if model_name else f"chat {provider_name}"
        with ctx.span(ai_span_name) as ai_span:
            ai_span.set_attribute("sentry.op", "gen_ai.chat")
            if completion_type:
                ai_span.set_attribute("llm.completion_type", completion_type)
            set_gen_ai_request_attributes(
                ai_span,
                provider=provider_name,
                model=model_name,
                operation=_LLM_OPERATION,
                organization_id=organization_id,
                project_id=project_id,
                params=completion_config.params or {},
            )

            try:
                with (
                    resolved_input_context(query.input) as resolved_input,
                    ctx.span("llm.provider.execute") as provider_span,
                ):
                    provider_span.set_attribute(GEN_AI_PROVIDER_NAME, provider_name)
                    provider_span.set_attribute(
                        "llm.operation.name", "provider.execute"
                    )
                    if completion_type:
                        provider_span.set_attribute(
                            "llm.completion_type", completion_type
                        )
                    if model_name:
                        provider_span.set_attribute(GEN_AI_REQUEST_MODEL, model_name)
                    # real blocking network call to referenced provider
                    response, error = _execute_provider_call(
                        func=provider_instance.execute,
                        completion_config=completion_config,
                        query=query,
                        credentials=langfuse_credentials,
                        session_id=conversation_id,
                        organization_id=organization_id,
                        project_id=project_id,
                        telemetry_span=provider_span,
                        resolved_input=resolved_input,
                        include_provider_raw_response=include_provider_raw_response,
                    )
            except ValueError as ve:
                ai_span.set_status(trace.Status(trace.StatusCode.ERROR, str(ve)))
                ctx.metrics_finished(provider=provider_name, model=model_name)
                return BlockResult(error=str(ve), llm_call_id=ctx.llm_call_id)

            if response:
                set_gen_ai_response_attributes(ai_span, response=response)
            else:
                ai_span.set_status(
                    trace.Status(trace.StatusCode.ERROR, error or "Unknown error")
                )

        if not response:
            ctx.metrics_finished(provider=provider_name, model=model_name)
            error_message = error or "Unknown error occurred"
            # ponytail: every provider failure retries, even deterministic 4xx (unbilled).
            # Upgrade: have providers return the error category.
            return BlockResult(
                error=error_message, llm_call_id=ctx.llm_call_id, retryable=True
            )

        output = response.response.output
        db_content = output.model_dump() if output else None
        if (
            isinstance(output, AudioOutput)
            and output.content.format == "base64"
            and ctx.llm_call_id
        ):
            db_content = _upload_tts_output(output, ctx) or db_content
        _update_call_record(response, db_content, ctx)
        ctx.metrics_finished(
            provider=provider_name,
            model=model_name,
            usage=response.usage,
        )

        return _run_output_guardrails(
            BlockResult(
                response=response,
                llm_call_id=ctx.llm_call_id,
                usage=response.usage,
                metadata=request_metadata,
            ),
            config_blob=config_blob,
            original_input_value=original_input_value,
            include_guardrail_metadata=include_guardrail_metadata,
            ctx=ctx,
        )

    except (Timeout, SoftTimeLimitExceeded):
        raise
    except HTTPException as e:
        log = logger.error if e.status_code >= 500 else logger.warning
        log(
            f"[execute_llm_call] HTTP error: {e.detail} | job_id={job_id}",
            exc_info=True,
        )
        return BlockResult(error=str(e.detail), llm_call_id=ctx.llm_call_id)
    except Exception as e:
        logger.error(
            f"[execute_llm_call] Unexpected error: {e} | job_id={job_id}",
            exc_info=True,
        )
        return BlockResult(
            error="Unexpected error occurred",
            llm_call_id=ctx.llm_call_id,
        )


def execute_job(
    request_data: dict,
    project_id: int,
    organization_id: int,
    job_id: str,
    task_id: str,
    task_instance,
    resource_type: str = WebhookResourceTypeEnum.LLM_CALL.value,
) -> dict:
    """Celery task to process an LLM request asynchronously.

    Also runs /decision/call jobs; `resource_type` labels their webhooks DECISION.

    Returns:
        dict: Serialized APIResponse[LLMCallResponse] on success, APIResponse[None] on failure
    """
    webhook_resource_type = WebhookResourceTypeEnum(resource_type)
    request = LLMCallRequest(**request_data)
    # Input guardrails merge into request.request_metadata in place; keep the client's copy for webhook_log.
    client_request_metadata = copy.deepcopy(request.request_metadata)
    job_uuid = UUID(job_id)
    callback_url_str = str(request.callback_url) if request.callback_url else None

    with log_context(
        tag="llm-call",
        lifecycle="llm.call.execute_job",
        job_id=job_uuid,
        task_id=task_id,
        project_id=project_id,
        org_id=organization_id,
    ):
        _set_traceability_attributes(
            trace.get_current_span(),
            job_id=job_uuid,
            trace_id=correlation_id.get(),
            project_id=project_id,
            organization_id=organization_id,
            task_id=task_id,
        )
        logger.info(
            f"[execute_job] Starting LLM job execution | job_id={job_id}, task_id={task_id}, callback_url {callback_url_str}"
        )

        try:
            with Session(engine) as session:
                job_crud = JobCrud(session=session)
                job_crud.update(
                    job_id=job_uuid, job_update=JobUpdate(status=JobStatus.PROCESSING)
                )

                langfuse_credentials = None
                if is_tracing_enabled(session=session, project_id=project_id):
                    langfuse_credentials = get_provider_credential(
                        session=session,
                        org_id=organization_id,
                        provider="langfuse",
                        project_id=project_id,
                    )

            result = execute_llm_call(
                config=request.config,
                query=request.query,
                job_id=job_uuid,
                project_id=project_id,
                organization_id=organization_id,
                request_metadata=request.request_metadata,
                langfuse_credentials=langfuse_credentials,
                include_provider_raw_response=request.include_provider_raw_response,
                include_guardrail_metadata=request.include_guardrail_metadata,
            )

            logger.info(
                f"[execute_job] Error if any during execution of job: {result.error}"
            )

            if result.success:
                if result.response:
                    tts_out = result.response.response.output
                    if isinstance(tts_out, AudioOutput) and tts_out.content.uri:
                        try:
                            with Session(engine) as s3_session:
                                storage = get_cloud_storage(s3_session, project_id)
                            tts_out.content.uri = storage.get_signed_url(
                                tts_out.content.uri, expires_in=3600
                            )
                        except Exception as e:
                            logger.warning(
                                f"[execute_job] Failed to generate presigned URL: {e} | job_id={job_uuid}",
                                exc_info=True,
                            )
                            tts_out.content.uri = None

                callback_response = APIResponse.success_response(
                    data=result.response, metadata=result.metadata
                )
                if callback_url_str:
                    webhook_secret = get_webhook_secret(project_id, organization_id)
                    with tracer.start_as_current_span("llm.send_callback") as cb_span:
                        cb_span.set_attribute(CALLBACK_URL, callback_url_str)
                        cb_span.set_attribute(CALLBACK_STATUS, "success")
                        _set_traceability_attributes(
                            cb_span,
                            job_id=job_uuid,
                            trace_id=correlation_id.get(),
                            project_id=project_id,
                            organization_id=organization_id,
                            task_id=task_id,
                        )
                        send_callback(
                            callback_url=callback_url_str,
                            data=callback_response.model_dump(),
                            webhook_secret=webhook_secret,
                            resource_type=webhook_resource_type,
                            resource_id=str(job_uuid),
                            project_id=project_id,
                            organization_id=organization_id,
                            request_metadata=client_request_metadata,
                        )

                with Session(engine) as session:
                    JobCrud(session=session).update(
                        job_id=job_uuid, job_update=JobUpdate(status=JobStatus.SUCCESS)
                    )
                    logger.info(
                        f"[execute_job] Successfully completed LLM job | job_id={job_id}, "
                        f"tokens={result.usage.total_tokens}"
                    )
                    return callback_response.model_dump()

            callback_response = APIResponse.failure_response(
                error=result.error or "Unknown error occurred",
                metadata=request.request_metadata,
            )
            return handle_job_error(
                job_uuid,
                callback_url_str,
                callback_response,
                organization_id=organization_id,
                project_id=project_id,
                request_metadata=client_request_metadata,
                resource_type=webhook_resource_type,
            )

        except (Timeout, SoftTimeLimitExceeded):
            logger.warning(
                f"[execute_job] LLM job timed out | job_id={job_uuid}, task_id={task_id}"
            )
            callback_response = APIResponse.failure_response(
                error="Task exceeded soft time limit",
                metadata=request.request_metadata,
            )
            handle_job_error(
                job_uuid,
                callback_url_str,
                callback_response,
                organization_id=organization_id,
                project_id=project_id,
                request_metadata=client_request_metadata,
                resource_type=webhook_resource_type,
            )
            raise

        except Exception as e:
            callback_response = APIResponse.failure_response(
                error="Unexpected error occurred",
                metadata=request.request_metadata,
            )
            logger.error(
                f"[execute_job] Unexpected error: {str(e)} | job_id={job_uuid}, task_id={task_id}",
                exc_info=True,
            )
            return handle_job_error(
                job_uuid,
                callback_url_str,
                callback_response,
                organization_id=organization_id,
                project_id=project_id,
                request_metadata=client_request_metadata,
                resource_type=webhook_resource_type,
            )
        finally:
            # Ensure task spans are pushed promptly so Sentry dashboards update faster.
            flush_telemetry()


def execute_chain_job(
    request_data: dict,
    project_id: int,
    organization_id: int,
    job_id: str,
    task_id: str,
    task_instance,
) -> dict:
    """Celery task to process an LLM Chain request asynchronously.

    Returns:
        dict: Serialized APIResponse[LLMChainResponse] on success, APIResponse[None] on failure
    """
    # imports to avoid circular dependency:
    from app.services.llm.chain.chain import ChainBlock, ChainContext, LLMChain
    from app.services.llm.chain.executor import ChainExecutor

    request = LLMChainRequest(**request_data)
    # Input guardrails merge into request.request_metadata in place; keep the client's copy for webhook_log.
    client_request_metadata = copy.deepcopy(request.request_metadata)
    job_uuid = UUID(job_id)
    callback_url_str = str(request.callback_url) if request.callback_url else None
    chain_uuid = None

    with log_context(
        tag="llm-chain",
        module=LogModuleEnum.LLM_CHAIN,
        lifecycle="llm.chain.execute_job",
        job_id=job_uuid,
        task_id=task_id,
        project_id=project_id,
        org_id=organization_id,
        total_blocks=len(request.blocks),
    ):
        _set_traceability_attributes(
            trace.get_current_span(),
            job_id=job_uuid,
            trace_id=correlation_id.get(),
            project_id=project_id,
            organization_id=organization_id,
            task_id=task_id,
        )
        logger.info(
            f"[execute_chain_job] Starting chain execution | "
            f"job_id={job_uuid}, total_blocks={len(request.blocks)}"
        )

        try:
            with Session(engine) as session:
                chain_record = create_llm_chain(
                    session,
                    job_id=job_uuid,
                    project_id=project_id,
                    organization_id=organization_id,
                    total_blocks=len(request.blocks),
                    input=serialize_input(request.query.input),
                    configs=[block.model_dump(mode="json") for block in request.blocks],
                )
                chain_uuid = chain_record.id
                _set_traceability_attributes(
                    trace.get_current_span(), chain_id=chain_uuid
                )

                logger.info(
                    f"[execute_chain_job] Created chain record | "
                    f"chain_id={chain_uuid}, job_id={job_uuid}"
                )

                langfuse_credentials = None
                if is_tracing_enabled(session=session, project_id=project_id):
                    langfuse_credentials = get_provider_credential(
                        session=session,
                        org_id=organization_id,
                        provider="langfuse",
                        project_id=project_id,
                    )

            context = ChainContext(
                job_id=job_uuid,
                chain_id=chain_uuid,
                project_id=project_id,
                organization_id=organization_id,
                langfuse_credentials=langfuse_credentials,
                request_metadata=request.request_metadata,
                total_blocks=len(request.blocks),
                callback_url=str(request.callback_url)
                if request.callback_url
                else None,
                intermediate_callback_flags=[
                    block.intermediate_callback for block in request.blocks
                ],
            )

            blocks = [
                ChainBlock(
                    config=block.config,
                    index=i,
                    context=context,
                    include_provider_raw_response=block.include_provider_raw_response,
                    conversation=block.conversation,
                    reply_language=block.reply_language,
                )
                for i, block in enumerate(request.blocks)
            ]

            chain = LLMChain(blocks, context)

            executor = ChainExecutor(chain=chain, context=context, request=request)
            return executor.run()

        except (Timeout, SoftTimeLimitExceeded) as err:
            logger.warning(
                f"[execute_chain_job] Chain job timed out | job_id={job_uuid}, task_id={task_id}"
            )

            callback_response = APIResponse.failure_response(
                error="Task exceeded soft time limit",
                metadata=request.request_metadata,
            )
            handle_job_error(
                job_uuid,
                callback_url_str,
                callback_response,
                organization_id=organization_id,
                project_id=project_id,
                chain_id=chain_uuid,
                resource_type=WebhookResourceTypeEnum.LLM_CHAIN,
                request_metadata=client_request_metadata,
            )
            raise

        except Exception as e:
            logger.error(
                f"[execute_chain_job] Failed: {e} | job_id={job_uuid}",
                exc_info=True,
            )

            callback_response = APIResponse.failure_response(
                error="Unexpected error occurred",
                metadata=request.request_metadata,
            )
            return handle_job_error(
                job_uuid,
                callback_url_str,
                callback_response,
                organization_id=organization_id,
                project_id=project_id,
                chain_id=chain_uuid,
                resource_type=WebhookResourceTypeEnum.LLM_CHAIN,
                request_metadata=client_request_metadata,
            )
        finally:
            # Ensure task spans are pushed promptly so Sentry dashboards update faster.
            flush_telemetry()
