import copy
import logging
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from opentelemetry import trace
from pydantic import TypeAdapter
from sqlmodel import Session

from app.api.deps import AuthContextDep, SessionDep
from app.api.docs.llm.examples import (
    DECISION_CALL_EXAMPLES,
    DECISION_CALL_RESPONSES,
    GET_DECISION_CALL_RESPONSES,
    LLM_CALL_EXAMPLES,
)
from app.api.openapi_docs import doc, request_examples
from app.api.permissions import Permission, require_permission
from app.core.cloud.storage import get_cloud_storage
from app.core.telemetry import log_context
from app.core.rate_monitor import monitor_rate
from app.crud.jobs import JobCrud
from app.crud.llm import get_llm_calls_by_job_id
from app.models import (
    LLMCallRequest,
    LLMCallResponse,
    LLMJobImmediatePublic,
    LLMJobPublic,
    JobStatus,
)
from app.models.config.config import ConfigTag
from app.models.job import JobType
from app.models.llm.request import DecisionCallRequest
from app.models.llm.response import LLMOutput, LLMResponse, Usage
from app.models.webhook_log import WebhookResourceTypeEnum
from app.services.llm.jobs import start_job
from app.utils import APIResponse, validate_callback_url, load_description

logger = logging.getLogger(__name__)

router = APIRouter(tags=["LLM"])

_LLM_OUTPUT_ADAPTER: TypeAdapter[LLMOutput] = TypeAdapter(LLMOutput)

PRESIGNED_AUDIO_URL_TTL_SECONDS = 3_600


def _resolve_llm_output(
    raw_content: dict[str, object],
    project_id: int,
    session: Session,
    job_id: UUID,
) -> LLMOutput:
    """Parse the persisted `llm_call.content` dict into the typed LLMOutput,
    presigning the audio URL in place first.

    Persisted TTS content marks a not-yet-presigned S3 path with format="uri" —
    not a valid AudioContent literal ("base64"/"url") — so that sentinel must be
    resolved to a real "url" before the dict can validate into the typed model.
    """
    inner = raw_content.get("content")
    if (
        raw_content.get("type") == "audio"
        and isinstance(inner, dict)
        and inner.get("format") == "uri"
    ):
        s3_path = inner.get("value", "")
        try:
            storage = get_cloud_storage(session, project_id)
            inner["value"] = storage.get_signed_url(
                s3_path, expires_in=PRESIGNED_AUDIO_URL_TTL_SECONDS
            )
        except Exception as e:
            logger.warning(
                f"[_resolve_llm_output] Failed to generate presigned URL for audio: {e} | job_id={job_id}"
            )
            inner["value"] = ""
        inner["format"] = "url"

    return _LLM_OUTPUT_ADAPTER.validate_python(raw_content)


llm_callback_router = APIRouter()


@llm_callback_router.post(
    "{$callback_url}",
    name="llm_callback",
)
def llm_callback_notification(body: APIResponse[LLMCallResponse]):
    """
    Callback endpoint specification for LLM call completion.

    The callback will receive:
    - On success: APIResponse with success=True and data containing LLMCallResponse
    - On failure: APIResponse with success=False and error message
    - metadata field will always be included if provided in the request
    """
    ...


@router.post(
    "/llm/call",
    description=load_description("llm/llm_call.md"),
    response_model=APIResponse[LLMJobImmediatePublic],
    callbacks=llm_callback_router.routes,
    dependencies=[
        Depends(require_permission(Permission.REQUIRE_PROJECT)),
        Depends(monitor_rate("llm_call")),
    ],
    openapi_extra=request_examples(LLM_CALL_EXAMPLES),
)
def llm_call(
    _current_user: AuthContextDep, session: SessionDep, request: LLMCallRequest
):
    """
    Endpoint to initiate an LLM call as a background job.
    Returns job information for polling.
    """
    project_id = _current_user.project_.id
    organization_id = _current_user.organization_.id

    with log_context(
        tag="llm-call",
        system="llm-call",
        lifecycle="api.llm.call",
        project_id=project_id,
        organization_id=organization_id,
        callback_enabled=request.callback_url is not None,
    ):
        span = trace.get_current_span()
        if span.is_recording():
            span.set_attribute("kaapi.project_id", project_id)
            span.set_attribute("kaapi.organization_id", organization_id)
            span.set_attribute("llm.callback_enabled", request.callback_url is not None)

        if request.callback_url:
            validate_callback_url(str(request.callback_url))

        job_id = start_job(
            db=session,
            request=request,
            project_id=project_id,
            organization_id=organization_id,
        )

        if span.is_recording():
            span.set_attribute("llm.job_id", str(job_id))

        job_crud = JobCrud(session=session)
        job = job_crud.get(job_id=job_id, project_id=project_id)

        if not job:
            raise HTTPException(status_code=404, detail="Job not found")

        message = "Your response is being generated and will be delivered via callback."
        if not request.callback_url:
            message = "Your response is being generated"

        job_response = LLMJobImmediatePublic(
            job_id=job.id,
            status=job.status.value,
            message=message,
            job_inserted_at=job.inserted_at,
            job_updated_at=job.updated_at,
        )

        return APIResponse.success_response(data=job_response)


@router.get(
    "/llm/call/{job_id}",
    description=load_description("llm/get_llm_call.md"),
    response_model=APIResponse[LLMJobPublic],
    dependencies=[Depends(require_permission(Permission.REQUIRE_PROJECT))],
)
def get_llm_call_status(
    _current_user: AuthContextDep,
    session: SessionDep,
    job_id: UUID,
) -> APIResponse[LLMJobPublic]:
    """
    Poll for LLM call job status and results.
    Returns job information with nested LLM response when complete.
    """
    return _job_status_response(_current_user, session, job_id, decision=False)


def _job_status_response(
    _current_user: AuthContextDep,
    session: Session,
    job_id: UUID,
    *,
    decision: bool,
) -> APIResponse[LLMJobPublic]:
    """Shared poll body; each endpoint sees only its own jobs (DECISION vs the rest)."""
    project_id = _current_user.project_.id

    with log_context(
        tag="llm-call",
        system="llm-call",
        lifecycle="api.llm.call.status",
        job_id=job_id,
        project_id=project_id,
        organization_id=_current_user.organization_.id,
    ):
        job_crud = JobCrud(session=session)
        job = job_crud.get(job_id=job_id, project_id=project_id)

        if not job or (job.job_type == JobType.DECISION) != decision:
            raise HTTPException(status_code=404, detail="Job not found")

        llm_call_response = None
        call_metadata: dict | None = None
        if job.status.value == JobStatus.SUCCESS:
            llm_calls = get_llm_calls_by_job_id(
                session=session, job_id=job_id, project_id=project_id
            )

            if llm_calls:
                # Get the first LLM call from the list which will be the only call for the job id
                # since we initially won't be using this endpoint for llm chains
                llm_call = llm_calls[0]
                raw_content = copy.deepcopy(llm_call.content)
                output = (
                    _resolve_llm_output(raw_content, project_id, session, job_id)
                    if isinstance(raw_content, dict)
                    else None
                )

                llm_response = LLMResponse(
                    provider_response_id=llm_call.provider_response_id or "",
                    conversation_id=llm_call.conversation_id,
                    provider=llm_call.provider,
                    model=llm_call.model,
                    output=output,
                )

                usage_payload = llm_call.usage
                if not usage_payload:
                    logger.warning(
                        f"[get_llm_call_status] Missing usage data for llm_call job_id={job_id}, project_id={project_id}"
                    )
                    usage_payload = {
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                    }

                llm_call_response = LLMCallResponse(
                    response=llm_response,
                    usage=Usage(**usage_payload),
                    provider_raw_response=None,
                )
                call_metadata = llm_call.metadata_

        job_response = LLMJobPublic(
            job_id=job.id,
            status=job.status.value,
            llm_response=llm_call_response,
            error_message=job.error_message,
        )

        return APIResponse.success_response(data=job_response, metadata=call_metadata)


@router.post(
    "/decision/call",
    description=load_description("llm/decision_call.md"),
    response_model=APIResponse[LLMJobImmediatePublic],
    callbacks=llm_callback_router.routes,
    dependencies=[Depends(require_permission(Permission.REQUIRE_PROJECT))],
    openapi_extra=request_examples(DECISION_CALL_EXAMPLES),
    **doc(responses=DECISION_CALL_RESPONSES),
)
def decision_call(
    _current_user: AuthContextDep, session: SessionDep, request: DecisionCallRequest
) -> APIResponse[LLMJobImmediatePublic]:
    """Start a Decision call as a background job; runs only DECISION-tagged configs."""
    project_id = _current_user.project_.id
    organization_id = _current_user.organization_.id

    with log_context(
        tag="decision-call",
        system="llm-call",
        lifecycle="api.decision.call",
        project_id=project_id,
        organization_id=organization_id,
        callback_enabled=request.callback_url is not None,
    ):
        if request.callback_url:
            validate_callback_url(str(request.callback_url))

        # The job runs it like any LLM call; DecisionCallRequest only narrows the input.
        llm_request = LLMCallRequest.model_validate(request.model_dump(mode="json"))
        job_id = start_job(
            db=session,
            request=llm_request,
            project_id=project_id,
            organization_id=organization_id,
            job_type=JobType.DECISION,
            resource_type=WebhookResourceTypeEnum.DECISION,
            config_tag=ConfigTag.DECISION,
        )

        job = JobCrud(session=session).get(job_id=job_id, project_id=project_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")

        message = "Your decision is being generated"
        if request.callback_url:
            message += " and will be delivered via callback."

        return APIResponse.success_response(
            data=LLMJobImmediatePublic(
                job_id=job.id,
                status=job.status.value,
                message=message,
                job_inserted_at=job.inserted_at,
                job_updated_at=job.updated_at,
            )
        )


@router.get(
    "/decision/call/{job_id}",
    description=load_description("llm/get_decision_call.md"),
    response_model=APIResponse[LLMJobPublic],
    dependencies=[Depends(require_permission(Permission.REQUIRE_PROJECT))],
    **doc(responses=GET_DECISION_CALL_RESPONSES),
)
def get_decision_call_status(
    _current_user: AuthContextDep,
    session: SessionDep,
    job_id: UUID,
) -> APIResponse[LLMJobPublic]:
    """Poll a Decision job; returns the decision result when complete."""
    return _job_status_response(_current_user, session, job_id, decision=True)
