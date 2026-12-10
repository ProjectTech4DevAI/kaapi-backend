import logging
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError

from app.api.deps import AuthContextDep, SessionDep
from app.api.docs.llm.examples import (
    DECISION_CALL_EXAMPLES,
    DECISION_CALL_RESPONSES,
    GET_DECISION_CALL_RESPONSES,
)
from app.api.openapi_docs import doc, request_examples
from app.api.permissions import Permission, require_permission
from app.core.telemetry import log_context
from app.crud.jobs import JobCrud
from app.crud.llm import get_llm_calls_by_job_id
from app.models import JobStatus, LLMCallRequest, LLMJobImmediatePublic
from app.models.config.config import ConfigTag
from app.models.job import JobType
from app.models.llm.decision import DecisionOutput
from app.models.llm.request import DecisionCallRequest
from app.models.llm.response import (
    DecisionCallResponse,
    DecisionJobPublic,
    DecisionLLMResponse,
    Usage,
)
from app.models.webhook_log import WebhookResourceTypeEnum
from app.services.llm.jobs import start_job
from app.utils import APIResponse, load_description, validate_callback_url

logger = logging.getLogger(__name__)

router = APIRouter(tags=["LLM"])

decision_callback_router = APIRouter()


@decision_callback_router.post(
    "{$callback_url}",
    name="decision_callback",
)
def decision_callback_notification(body: APIResponse[DecisionCallResponse]):
    """Callback payload sent to `callback_url` when a Decision call finishes."""
    ...


@router.post(
    "/decisions/call",
    description=load_description("llm/decision_call.md"),
    response_model=APIResponse[LLMJobImmediatePublic],
    callbacks=decision_callback_router.routes,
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
        org_id=organization_id,
        callback_enabled=request.callback_url is not None,
    ):
        if request.callback_url:
            validate_callback_url(str(request.callback_url))

        # The job runs it like any LLM call; DecisionCallRequest only narrows the input.
        try:
            llm_request = LLMCallRequest.model_validate(request.model_dump(mode="json"))
        except ValidationError as e:
            raise RequestValidationError(e.errors()) from e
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
    "/decisions/call/{job_id}",
    description=load_description("llm/get_decision_call.md"),
    response_model=APIResponse[DecisionJobPublic],
    dependencies=[Depends(require_permission(Permission.REQUIRE_PROJECT))],
    **doc(responses=GET_DECISION_CALL_RESPONSES),
)
def get_decision_call_status(
    _current_user: AuthContextDep,
    session: SessionDep,
    job_id: UUID,
) -> APIResponse[DecisionJobPublic]:
    """Poll a Decision job; returns the decision result when complete."""
    project_id = _current_user.project_.id

    with log_context(
        tag="decision-call",
        system="llm-call",
        lifecycle="api.decision.call.status",
        job_id=str(job_id),
        project_id=project_id,
        org_id=_current_user.organization_.id,
    ):
        job = JobCrud(session=session).get(job_id=job_id, project_id=project_id)
        if not job or job.job_type != JobType.DECISION:
            raise HTTPException(status_code=404, detail="Job not found")

        decision_response = None
        call_metadata: dict[str, object] | None = None
        if job.status.value == JobStatus.SUCCESS:
            llm_calls = get_llm_calls_by_job_id(
                session=session, job_id=job_id, project_id=project_id
            )
            if llm_calls:
                llm_call = llm_calls[0]
                usage_payload = llm_call.usage
                if not usage_payload:
                    logger.warning(
                        f"[get_decision_call_status] Missing usage data | job_id={job_id}, project_id={project_id}"
                    )
                    usage_payload = {
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                    }
                decision_response = DecisionCallResponse(
                    response=DecisionLLMResponse(
                        provider_response_id=llm_call.provider_response_id or "",
                        conversation_id=llm_call.conversation_id,
                        provider=llm_call.provider,
                        model=llm_call.model,
                        output=DecisionOutput.model_validate(llm_call.content)
                        if isinstance(llm_call.content, dict)
                        else None,
                    ),
                    usage=Usage(**usage_payload),
                    provider_raw_response=None,
                )
                call_metadata = llm_call.metadata_

        return APIResponse.success_response(
            data=DecisionJobPublic(
                job_id=job.id,
                status=job.status.value,
                llm_response=decision_response,
                error_message=job.error_message,
            ),
            metadata=call_metadata,
        )
