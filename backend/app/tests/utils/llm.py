from datetime import datetime
from typing import Any
from uuid import UUID

from sqlmodel import Session

from app.crud import JobCrud
from app.crud.llm import create_llm_call, update_llm_call_response
from app.models import Job, JobType
from app.models.llm import LlmCall, LLMCallRequest
from app.models.llm.request import (
    ConfigBlob,
    LLMCallConfig,
    QueryParams,
    build_kaapi_completion_config,
)
from app.models.llm.response import (
    LLMCallResponse,
    LLMResponse,
    TextContent,
    TextOutput,
    Usage,
)
from app.tests.utils.test_data import build_decision_config_blob
from app.tests.utils.utils import get_organization, get_project
from app.tests.utils.test_data import OPENAI_DEFAULT_MODEL


def create_aged_llm_call(
    db: Session,
    *,
    updated_at: datetime,
    job_id: UUID,
    input: str = "what is the capital of France?",
    content: dict[str, Any] | None = None,
) -> LlmCall:
    """Persist an LlmCall with an explicit `updated_at`, for retention tests."""
    project = get_project(db, "Dalgo")
    organization = get_organization(db)

    llm_call = LlmCall(
        job_id=job_id,
        project_id=project.id,
        organization_id=organization.id,
        input=input,
        input_type="text",
        output_type="text",
        provider="openai",
        model="gpt-4o",
        content=content,
    )
    db.add(llm_call)
    db.commit()

    # updated_at has a server/model default, so it is overwritten after insert.
    llm_call.updated_at = updated_at
    db.add(llm_call)
    db.commit()
    db.refresh(llm_call)

    return llm_call


def create_llm_job(db: Session) -> Job:
    """Create a persisted LLM_API job for use in tests."""
    project = get_project(db, "Dalgo")
    return JobCrud(db).create(
        job_type=JobType.LLM_API, trace_id="test-llm-trace", project_id=project.id
    )


def create_llm_call_with_response(
    db: Session,
    job_id,
    project_id: int,
    organization_id: int,
) -> LLMCallResponse:
    """
    Create a persisted LlmCall with a completed response for use in tests.

    Uses a standard OpenAI text-completion config and fixed response values
    so tests can assert against predictable data.
    """
    config_blob = ConfigBlob(
        completion=build_kaapi_completion_config(
            provider="openai",
            params={
                "model": OPENAI_DEFAULT_MODEL,
                "instructions": "You are helpful.",
                "temperature": 0.7,
            },
            type="text",
        )
    )

    llm_call = create_llm_call(
        db,
        request=LLMCallRequest(
            query=QueryParams(input="What is the capital of France?"),
            config=LLMCallConfig(blob=config_blob),
        ),
        job_id=job_id,
        project_id=project_id,
        organization_id=organization_id,
        resolved_config=config_blob,
        original_provider="openai",
    )

    update_llm_call_response(
        db,
        llm_call_id=llm_call.id,
        provider_response_id="resp_abc123",
        content={"type": "text", "content": {"format": "text", "value": "Paris"}},
        usage={
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
            "reasoning_tokens": None,
        },
    )

    return llm_call


DECISION_RESPONSE_CONTENT = {
    "type": "decision",
    "content": {
        "decision_type": "classification",
        "choice": "watching video",
        "confidence": 0.94,
        "probabilities": {
            "watching video": 0.94,
            "students working": 0.05,
            "uncertain": 0.01,
        },
    },
}


def create_decision_call_with_response(
    db: Session, project_id: int, organization_id: int
) -> Job:
    """Persisted DECISION job whose llm_call holds a finished decision."""
    job = JobCrud(db).create(
        job_type=JobType.DECISION, trace_id="test-decision-trace", project_id=project_id
    )
    config_blob = build_decision_config_blob()
    llm_call = create_llm_call(
        db,
        request=LLMCallRequest(
            query=QueryParams(input="Twelve students watch a science video."),
            config=LLMCallConfig(blob=config_blob),
        ),
        job_id=job.id,
        project_id=project_id,
        organization_id=organization_id,
        resolved_config=config_blob,
        original_provider="openai",
    )
    update_llm_call_response(
        db,
        llm_call_id=llm_call.id,
        provider_response_id="openai-decision-abc123",
        content=DECISION_RESPONSE_CONTENT,
        usage={
            "input_tokens": 2038,
            "output_tokens": 0,
            "total_tokens": 2038,
            "reasoning_tokens": None,
        },
    )
    return job


def create_llm_call_with_audio_uri_response(
    db: Session,
    job_id,
    project_id: int,
    organization_id: int,
    s3_path: str = "s3://bucket/audio/output.wav",
) -> LLMCallResponse:
    """
    Create a persisted LlmCall with audio content stored as an S3 URI.

    Simulates the TTS path where audio is uploaded to S3 and stored with
    format='uri' (internal format, must be swapped to presigned URL on read).
    """
    config_blob = ConfigBlob(
        completion=build_kaapi_completion_config(
            provider="openai",
            params={
                "model": OPENAI_DEFAULT_MODEL,
                "instructions": "You are helpful.",
                "temperature": 0.7,
            },
            type="text",
        )
    )

    llm_call = create_llm_call(
        db,
        request=LLMCallRequest(
            query=QueryParams(input="Say hello"),
            config=LLMCallConfig(blob=config_blob),
        ),
        job_id=job_id,
        project_id=project_id,
        organization_id=organization_id,
        resolved_config=config_blob,
        original_provider="openai",
    )

    update_llm_call_response(
        db,
        llm_call_id=llm_call.id,
        provider_response_id="resp_tts_xyz",
        content={
            "type": "audio",
            "content": {
                "format": "uri",
                "value": s3_path,
                "mime_type": "audio/wav",
            },
        },
        usage={
            "input_tokens": 5,
            "output_tokens": 0,
            "total_tokens": 5,
            "reasoning_tokens": None,
        },
    )

    return llm_call


def text_llm_call_response(
    text: str = "generated answer",
    *,
    provider_response_id: str = "resp_1",
    model: str = "gpt-4o",
    usage: Usage | None = None,
    provider_raw_response: dict[str, Any] | None = None,
) -> LLMCallResponse:
    return LLMCallResponse(
        response=LLMResponse(
            provider_response_id=provider_response_id,
            provider="openai",
            model=model,
            output=TextOutput(content=TextContent(value=text)),
        ),
        usage=usage or Usage(input_tokens=5, output_tokens=7, total_tokens=12),
        provider_raw_response=provider_raw_response,
    )
