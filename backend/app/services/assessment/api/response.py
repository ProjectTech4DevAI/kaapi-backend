"""RESPONSE assessment: the pre-filter and assessment as direct provider calls on one row.

Requests, clients and parsing are the batch / llm-call ones; the run row records the stage
state and the result goes out by callback. No connection is held across a provider call or
the callback, and a redelivered task never calls the provider again.
"""

import logging
import math
import time
from functools import partial
from http import HTTPStatus
from typing import Any, cast
from uuid import UUID

import anthropic
import httpx
import openai
from gevent import Timeout
from google.genai import errors as genai_errors
from sqlmodel import Session

from app.core.config import settings
from app.core.db import engine
from app.core.util import now
from app.crud.assessment import api
from app.models.assessment import (
    Assessment,
    AssessmentOutput,
    AssessmentResult,
    AssessmentRun,
    AssessmentStatus,
    BatchRunState,
    ParsedResult,
    PreFilter,
    PreFilterVerdict,
    StageStatus,
)
from app.models.config.assessment_blob import AssessmentConfigBlob
from app.models.llm.constants import DEFAULT_ASSESSMENT_BATCH_MAX_TOKENS
from app.services.assessment.api.batch import (
    PipelineStage,
    StageKind,
    build_stage_requests,
    column_kinds,
    parse_one,
    parse_verdict,
    stage_params,
    stage_prompt,
    stage_provider_model,
)
from app.services.assessment.api.callbacks import deliver
from app.services.assessment.utils.parsing import parse_assessment_text
from app.services.llm.providers.registry import LLMProvider, get_llm_provider

logger = logging.getLogger(__name__)

ROW = "0"
INTERRUPTED_MESSAGE = (
    "[KAAPI] The assessment was interrupted before it finished. "
    "Retry the request; contact Kaapi if it persists."
)


def _is_transient(exc: BaseException) -> bool:
    """Rate limit, 5xx or a dropped connection: worth another attempt while the budget lasts."""
    if isinstance(exc, genai_errors.ClientError):
        return exc.code == HTTPStatus.TOO_MANY_REQUESTS
    return isinstance(
        exc,
        (
            openai.RateLimitError,
            openai.InternalServerError,
            openai.APIConnectionError,
            anthropic.RateLimitError,
            anthropic.InternalServerError,
            anthropic.OverloadedError,
            anthropic.APIConnectionError,
            genai_errors.ServerError,
            httpx.TransportError,
        ),
    )


# SDK retries are off at every call site; _call_provider retries within one budget instead.
def _call_openai(
    client: Any, request: dict[str, Any], timeout: float
) -> dict[str, Any]:
    response = client.with_options(timeout=timeout, max_retries=0).responses.create(
        **request["body"]
    )
    body = response.model_dump(mode="json")
    return {"response": {"status_code": HTTPStatus.OK, "body": body}}


def _call_anthropic(
    client: Any, request: dict[str, Any], timeout: float
) -> dict[str, Any]:
    # The batch API injects max_tokens at batch level; a single call must carry it.
    params = {"max_tokens": DEFAULT_ASSESSMENT_BATCH_MAX_TOKENS, **request["params"]}
    response = client.with_options(timeout=timeout, max_retries=0).messages.create(
        **params
    )
    return {"response": response.model_dump(mode="json")}


def _call_google(
    client: Any, model: str, request: dict[str, Any], timeout: float
) -> dict[str, Any]:
    body = request["request"]
    config = dict(body.get("generationConfig", {}))
    if "systemInstruction" in body:
        config["systemInstruction"] = body["systemInstruction"]
    # google-genai takes the timeout in milliseconds; without retry_options it uses the client's retries.
    config["http_options"] = {
        "timeout": math.ceil(timeout * 1000),
        "retry_options": {"attempts": 1},
    }
    response = client.models.generate_content(
        model=model, contents=body["contents"], config=config
    )
    return {"response": response.model_dump(mode="json", by_alias=True)}


def _dispatch(
    provider_name: str, client: Any, model: str, request: dict[str, Any], timeout: float
) -> dict[str, Any]:
    if provider_name == LLMProvider.OPENAI:
        return _call_openai(client, request, timeout)
    if provider_name == LLMProvider.ANTHROPIC:
        return _call_anthropic(client, request, timeout)
    if provider_name == LLMProvider.GOOGLE_GCP:
        return _call_google(client.genai, model, request, timeout)
    return _call_google(client, model, request, timeout)


def _call_provider(
    provider_name: str, client: Any, model: str, request: dict[str, Any]
) -> dict[str, Any]:
    """Send one batch-shaped request; the raw response comes back in batch-result shape.

    Transient errors are retried, but every attempt shares one ASSESSMENT_RESPONSE_PROVIDER_TIMEOUT_SECONDS budget.
    """
    deadline = time.monotonic() + settings.ASSESSMENT_RESPONSE_PROVIDER_TIMEOUT_SECONDS
    attempt = 1
    while True:
        try:
            return _dispatch(
                provider_name, client, model, request, deadline - time.monotonic()
            )
        except Exception as exc:
            backoff = attempt
            out_of_budget = deadline - time.monotonic() <= backoff
            if (
                attempt >= settings.ASSESSMENT_RESPONSE_PROVIDER_MAX_ATTEMPTS
                or out_of_budget
                or not _is_transient(exc)
            ):
                raise
            logger.warning(
                f"[_call_provider] Transient provider error, retrying | "
                f"provider: {provider_name} | attempt: {attempt} | error: {type(exc).__name__}"
            )
            time.sleep(backoff)
            attempt += 1


def _run_stage(
    *,
    blob: AssessmentConfigBlob,
    stage: str,
    row: dict[str, str],
    organization_id: int,
    project_id: int,
) -> ParsedResult:
    """One provider call for the row, made after the connection is released; a provider error comes back as the row's error."""
    provider_name, model = stage_provider_model(blob, stage)
    input_columns = blob.input_columns()
    text_columns, attachments = column_kinds(list(input_columns), input_columns)
    with Session(engine) as session:
        requests, _ = build_stage_requests(
            session=session,
            provider_name=provider_name,
            rows=[row],
            text_columns=text_columns,
            attachments=attachments,
            prompt=stage_prompt(blob, stage),
            params=stage_params(blob, stage),
            organization_id=organization_id,
            project_id=project_id,
        )
        client = get_llm_provider(
            session=session,
            provider_type=provider_name,
            project_id=project_id,
            organization_id=organization_id,
        ).client
    try:
        raw = _call_provider(provider_name, client, model, requests[0])
    except Exception as exc:
        raw = {"error": {"message": str(exc)}}
    return parse_one(raw, provider_name)


def _begin_stage(execution_id: int, state: BatchRunState, stage: str) -> None:
    state["stage"] = stage
    state["stage_status"] = StageStatus.PROCESSING.value
    with Session(engine) as session:
        execution = session.get_one(AssessmentRun, execution_id)
        api.save_execution_state(session=session, execution=execution, state=state)


def _assess(
    *,
    execution_id: int,
    assessment: Assessment,
    state: BatchRunState,
    blob: AssessmentConfigBlob,
) -> AssessmentResult:
    run_stage = partial(
        _run_stage,
        blob=blob,
        row=(assessment.input or {})["data"],
        organization_id=assessment.organization_id,
        project_id=assessment.project_id,
    )

    verdicts: dict[str, PreFilterVerdict] = {}
    pre_filters = [
        step for step in state["pipeline"] if step["kind"] != StageKind.ASSESSMENT
    ]
    for step in pre_filters:
        stage = step["stage"]
        _begin_stage(execution_id, state, stage)
        out = run_stage(stage=stage)
        # A failed call fails open, as in BATCH; the error is still reported on the stage.
        verdict = parse_verdict(out["output"])
        verdicts[stage] = PreFilterVerdict(**verdict, error=out["error"])
        state.setdefault("verdicts", {})[stage] = {ROW: verdict}
        state.setdefault("counters", {})[stage] = {
            "total": 1,
            "passed": int(verdict["verdict"]),
            "rejected": int(not verdict["verdict"]),
        }
        if out["error"]:
            state.setdefault("stage_errors", {})[stage] = {ROW: out["error"]}
        elif step["kind"] == StageKind.GATE and not verdict["verdict"]:
            state["gate_passed"][0] = False
        state["stage_status"] = StageStatus.COMPLETED.value

    pre_filter = PreFilter(**verdicts) if verdicts else None
    if not state["gate_passed"][0] or blob.assessment is None:
        return AssessmentResult(output=AssessmentOutput(pre_filter=pre_filter))

    _begin_stage(execution_id, state, PipelineStage.ASSESSMENT.value)
    out = run_stage(stage=PipelineStage.ASSESSMENT.value)
    if out["error"]:
        state.setdefault("stage_errors", {})[PipelineStage.ASSESSMENT.value] = {
            ROW: out["error"]
        }
    state["stage_status"] = StageStatus.COMPLETED.value
    return AssessmentResult(
        output=AssessmentOutput(
            assessment=parse_assessment_text(out), pre_filter=pre_filter
        ),
        error=out["error"],
    )


def _outcome(
    state: BatchRunState, result: AssessmentResult | None, failure: str | None
) -> tuple[AssessmentStatus, str | None]:
    """Final status and the run's error message (stage-prefixed)."""
    if failure is not None:
        started = state["stage_status"] == StageStatus.PROCESSING.value
        message = f"{state['stage']}: {failure}" if started else failure
        return AssessmentStatus.FAILED, message

    errors = state.get("stage_errors") or {}
    message = (
        "; ".join(f"{stage}: {rows[ROW]}" for stage, rows in errors.items()) or None
    )
    if result and result.error:
        return AssessmentStatus.FAILED, message
    status = (
        AssessmentStatus.COMPLETED_WITH_ERRORS if errors else AssessmentStatus.COMPLETED
    )
    return status, message


def _finalize(
    *,
    execution_id: int,
    assessment_id: UUID,
    from_status: AssessmentStatus,
    state: BatchRunState,
    status: AssessmentStatus,
    message: str | None,
    result: AssessmentResult | None,
    failure: str | None,
) -> bool:
    """Record the outcome and deliver it, once per run; False when another delivery already finished it."""
    if status == AssessmentStatus.FAILED:
        if state["stage_status"] != StageStatus.PENDING.value:
            state["stage_status"] = StageStatus.FAILED.value
        if message:
            state["error"] = message
    if result:
        state["result"] = result.model_dump(mode="json")

    with Session(engine) as session:
        if not api.finish_execution(
            session=session,
            execution_id=execution_id,
            assessment_id=assessment_id,
            from_status=from_status,
            status=status,
            state=state,
            error_message=message,
        ):
            return False
        assessment = session.get_one(Assessment, assessment_id)

    # A RESPONSE run records no result files, so deliver never uses the closed session.
    deliver(
        session=session,
        assessment=assessment,
        result=result,
        callback_url=cast(str, state["callback_url"]),
        request_metadata=state["request_metadata"],
        failure_message=failure,
    )
    return True


def _claim(execution_id: int) -> tuple[AssessmentRun, Assessment] | None:
    """The run and its parent once this delivery has taken the run; None when it was already taken."""
    with Session(engine) as session:
        if not api.claim_execution(session=session, execution_id=execution_id):
            return None
        execution = session.get_one(AssessmentRun, execution_id)
        return execution, session.get_one(Assessment, execution.assessment_id)


def run_response_assessment(*, execution_id: int) -> int | None:
    """Assess one row, record the run and deliver the result or the failure by callback.

    A redelivery returns fail_interrupted's recheck delay when the first worker may still be running.
    """
    claimed = _claim(execution_id)
    if claimed is None:
        # Only a redelivery finds the run already taken: finished, still running, or lost mid-run.
        return fail_interrupted(execution_id=execution_id)
    execution, assessment = claimed

    state = cast(BatchRunState, dict(execution.execution or {}))
    result: AssessmentResult | None = None
    failure: str | None = None
    try:
        with Session(engine) as session:
            blob = api.get_config_blob(
                session=session, execution=execution, project_id=assessment.project_id
            )
        result = _assess(
            execution_id=execution_id, assessment=assessment, state=state, blob=blob
        )
    except (Exception, Timeout) as exc:  # gevent's Timeout is a BaseException
        failure = str(exc)

    status, message = _outcome(state, result, failure)
    _finalize(
        execution_id=execution_id,
        assessment_id=assessment.id,
        from_status=AssessmentStatus.PROCESSING,
        state=state,
        status=status,
        message=message,
        result=result,
        failure=failure,
    )
    return None


def fail_interrupted(*, execution_id: int) -> int | None:
    """Fail a run its worker abandoned and deliver that outcome; no-op once the run has finished.

    A PROCESSING run touched within CELERY_TASK_TIME_LIMIT may still have a live worker:
    it is left alone and the seconds until it counts as abandoned are returned.
    """
    with Session(engine) as session:
        execution = session.get(AssessmentRun, execution_id)
        if execution is None or execution.status not in (
            AssessmentStatus.PENDING,
            AssessmentStatus.PROCESSING,
        ):
            return None
        if execution.status == AssessmentStatus.PROCESSING:
            idle = (now() - execution.updated_at).total_seconds()
            if idle < settings.CELERY_TASK_TIME_LIMIT:
                logger.info(
                    f"[fail_interrupted] Run may still be running; rechecking later | "
                    f"execution_id: {execution_id}"
                )
                return math.ceil(settings.CELERY_TASK_TIME_LIMIT - idle)
        state = cast(BatchRunState, dict(execution.execution or {}))
        assessment_id = execution.assessment_id
        # Fail only the status seen here, so a delivery that claims the run meanwhile is not overridden.
        observed = execution.status

    if _finalize(
        execution_id=execution_id,
        assessment_id=assessment_id,
        from_status=observed,
        state=state,
        status=AssessmentStatus.FAILED,
        message=INTERRUPTED_MESSAGE,
        result=None,
        failure=INTERRUPTED_MESSAGE,
    ):
        logger.error(
            f"[fail_interrupted] Worker stopped before finishing; run failed | "
            f"execution_id: {execution_id}"
        )
    return None
