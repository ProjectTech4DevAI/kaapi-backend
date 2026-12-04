import base64
import json
from uuid import uuid4

import pytest
from sqlmodel import Session

from app.crud.llm import (
    create_llm_call,
    get_llm_call_by_id,
    get_llm_calls_by_job_id,
    serialize_input,
    update_llm_call_input,
    update_llm_call_response,
)
from app.models.llm.request import (
    AudioContent,
    AudioInput,
    ImageContent,
    ImageInput,
    TextContent,
    TextInput,
)
from app.models import Project, Organization
from app.models.llm import (
    ConfigBlob,
    LLMCallRequest,
    QueryParams,
)
from app.models.llm.request import (
    LLMCallConfig,
    build_kaapi_completion_config,
)
from app.tests.utils.utils import get_project, get_organization
from app.tests.utils.llm import create_llm_job
from app.tests.utils.test_data import build_decision_config_blob
from app.tests.utils.test_data import OPENAI_DEFAULT_MODEL


@pytest.fixture
def test_project(db: Session) -> Project:
    return get_project(db)


@pytest.fixture
def test_organization(db: Session) -> Organization:
    return get_organization(db)


@pytest.fixture
def test_job(db: Session):
    return create_llm_job(db)


@pytest.fixture
def text_config_blob() -> ConfigBlob:
    """Create a text completion config blob."""
    return ConfigBlob(
        completion=build_kaapi_completion_config(
            provider="openai",
            params={
                "model": "gpt-4o",
                "instructions": "You are a helpful assistant",
                "temperature": 0.7,
            },
            type="text",
        )
    )


@pytest.fixture
def stt_config_blob() -> ConfigBlob:
    """Create a speech-to-text config blob."""
    return ConfigBlob(
        completion=build_kaapi_completion_config(
            provider="google",
            params={
                "model": "whisper-1",
                "instructions": "Transcribe",
                "input_language": "en",
            },
            type="stt",
        )
    )


@pytest.fixture
def tts_config_blob() -> ConfigBlob:
    """Create a text-to-speech config blob."""
    return ConfigBlob(
        completion=build_kaapi_completion_config(
            provider="google",
            params={
                "model": "tts-1",
                "voice": "alloy",
                "language": "en",
            },
            type="tts",
        )
    )


class TestSerializeInput:
    """Tests for serialize_input — pure unit tests, no DB needed."""

    def test_string_passthrough(self) -> None:
        assert serialize_input("plain text") == "plain text"

    def test_text_input(self) -> None:
        ti = TextInput(content=TextContent(value="hello world"))
        assert serialize_input(ti) == "hello world"

    def test_audio_base64_stores_metadata(self) -> None:
        b64_value = "AAAA"  # 4 chars → ~3 bytes
        ai = AudioInput(content=AudioContent(value=b64_value, mime_type="audio/wav"))
        result = json.loads(serialize_input(ai))
        assert result["type"] == "audio"
        assert result["format"] == "base64"
        assert result["mime_type"] == "audio/wav"
        assert result["size_bytes"] == len(b64_value) * 3 // 4

    def test_audio_url_stores_url(self) -> None:
        url = "https://cdn.example.com/audio.wav"
        ai = AudioInput(
            content=AudioContent(format="url", value=url, mime_type="audio/wav")
        )
        result = json.loads(serialize_input(ai))
        assert result["type"] == "audio"
        assert result["format"] == "url"
        assert result["url"] == url
        assert result["mime_type"] == "audio/wav"
        assert "size_bytes" not in result

    def test_image_url_stores_url(self) -> None:
        url = "https://example.com/media/classroom-photo.jpg"
        image = ImageInput(
            content=ImageContent(format="url", value=url, mime_type="image/jpeg")
        )

        assert json.loads(serialize_input(image)) == {
            "type": "image",
            "images": [{"format": "url", "mime_type": "image/jpeg", "url": url}],
        }

    def test_image_base64_stores_size_not_data(self) -> None:
        b64_value = "A" * 400  # decodes to 300 bytes
        image = ImageInput(
            content=[
                ImageContent(format="base64", value=b64_value, mime_type="image/png")
            ]
        )

        stored = serialize_input(image)

        assert b64_value not in stored
        assert json.loads(stored)["images"] == [
            {"format": "base64", "mime_type": "image/png", "size_bytes": 300}
        ]

    def test_multimodal_list_stores_each_part(self) -> None:
        url = "https://example.com/media/classroom-photo.jpg"
        parts = [
            TextInput(content=TextContent(value="Grade 6")),
            ImageInput(
                content=ImageContent(format="url", value=url, mime_type="image/jpeg")
            ),
        ]

        assert json.loads(serialize_input(parts)) == [
            {"type": "text", "value": "Grade 6"},
            {
                "type": "image",
                "images": [{"format": "url", "mime_type": "image/jpeg", "url": url}],
            },
        ]


def test_create_llm_call_decision(
    db: Session,
    test_job,
    test_project: Project,
    test_organization: Organization,
) -> None:
    config_blob = build_decision_config_blob()
    request = LLMCallRequest(
        query=QueryParams(input="Students watch a video."),
        config=LLMCallConfig(blob=config_blob),
    )

    llm_call = create_llm_call(
        db,
        request=request,
        job_id=test_job.id,
        project_id=test_project.id,
        organization_id=test_organization.id,
        resolved_config=config_blob,
        original_provider="openai",
    )

    assert llm_call.input_type == "text"
    assert llm_call.output_type == "decision"
    assert llm_call.model == OPENAI_DEFAULT_MODEL


def test_create_llm_call_text(
    db: Session,
    test_job,
    test_project: Project,
    test_organization: Organization,
    text_config_blob: ConfigBlob,
) -> None:
    """Test creating a text completion LLM call."""
    request = LLMCallRequest(
        query=QueryParams(input="Hello, how are you?"),
        config=LLMCallConfig(blob=text_config_blob),
    )

    llm_call = create_llm_call(
        db,
        request=request,
        job_id=test_job.id,
        project_id=test_project.id,
        organization_id=test_organization.id,
        resolved_config=text_config_blob,
        original_provider="openai",
    )

    assert llm_call.id is not None
    assert llm_call.job_id == test_job.id
    assert llm_call.project_id == test_project.id
    assert llm_call.organization_id == test_organization.id
    assert llm_call.input == "Hello, how are you?"
    assert llm_call.input_type == "text"
    assert llm_call.output_type == "text"
    assert llm_call.provider == "openai"
    assert llm_call.model == "gpt-4o"
    assert llm_call.config is not None
    assert "config_blob" in llm_call.config


def test_create_llm_call_stt(
    db: Session,
    test_job,
    test_project: Project,
    test_organization: Organization,
    stt_config_blob: ConfigBlob,
) -> None:
    """Test creating a speech-to-text LLM call."""
    request = LLMCallRequest(
        query=QueryParams(input="/path/to/audio.wav"),
        config=LLMCallConfig(blob=stt_config_blob),
    )

    llm_call = create_llm_call(
        db,
        request=request,
        job_id=test_job.id,
        project_id=test_project.id,
        organization_id=test_organization.id,
        resolved_config=stt_config_blob,
        original_provider="openai",
    )

    assert llm_call.input_type == "audio"
    assert llm_call.output_type == "text"
    assert llm_call.model == "whisper-1"


def test_create_llm_call_tts(
    db: Session,
    test_job,
    test_project: Project,
    test_organization: Organization,
    tts_config_blob: ConfigBlob,
) -> None:
    """Test creating a text-to-speech LLM call."""
    request = LLMCallRequest(
        query=QueryParams(input="Hello world"),
        config=LLMCallConfig(blob=tts_config_blob),
    )

    llm_call = create_llm_call(
        db,
        request=request,
        job_id=test_job.id,
        project_id=test_project.id,
        organization_id=test_organization.id,
        resolved_config=tts_config_blob,
        original_provider="openai",
    )

    assert llm_call.input_type == "text"
    assert llm_call.output_type == "audio"
    assert llm_call.model == "tts-1"


def test_create_llm_call_with_stored_config(
    db: Session,
    test_job,
    test_project: Project,
    test_organization: Organization,
    text_config_blob: ConfigBlob,
) -> None:
    """Test creating an LLM call with a stored config reference."""
    config_id = uuid4()
    request = LLMCallRequest(
        query=QueryParams(input="Test input"),
        config=LLMCallConfig(id=config_id, version=1),
    )

    llm_call = create_llm_call(
        db,
        request=request,
        job_id=test_job.id,
        project_id=test_project.id,
        organization_id=test_organization.id,
        resolved_config=text_config_blob,
        original_provider="openai",
    )

    assert llm_call.config is not None
    assert "config_id" in llm_call.config
    assert llm_call.config["config_id"] == str(config_id)
    assert llm_call.config["config_version"] == 1


def test_get_llm_call_by_id(
    db: Session,
    test_job,
    test_project: Project,
    test_organization: Organization,
    text_config_blob: ConfigBlob,
) -> None:
    """Test fetching an LLM call by ID."""
    request = LLMCallRequest(
        query=QueryParams(input="Test input"),
        config=LLMCallConfig(blob=text_config_blob),
    )

    created = create_llm_call(
        db,
        request=request,
        job_id=test_job.id,
        project_id=test_project.id,
        organization_id=test_organization.id,
        resolved_config=text_config_blob,
        original_provider="openai",
    )

    fetched = get_llm_call_by_id(db, created.id)
    assert fetched is not None
    assert fetched.id == created.id
    assert fetched.input == "Test input"


def test_get_llm_call_by_id_with_project_scope(
    db: Session,
    test_job,
    test_project: Project,
    test_organization: Organization,
    text_config_blob: ConfigBlob,
) -> None:
    """Test fetching an LLM call with project scoping."""
    request = LLMCallRequest(
        query=QueryParams(input="Test input"),
        config=LLMCallConfig(blob=text_config_blob),
    )

    created = create_llm_call(
        db,
        request=request,
        job_id=test_job.id,
        project_id=test_project.id,
        organization_id=test_organization.id,
        resolved_config=text_config_blob,
        original_provider="openai",
    )

    # Should find with correct project
    fetched = get_llm_call_by_id(db, created.id, project_id=test_project.id)
    assert fetched is not None

    # Should not find with wrong project
    fetched_wrong = get_llm_call_by_id(db, created.id, project_id=99999)
    assert fetched_wrong is None


def test_get_llm_call_by_id_not_found(db: Session) -> None:
    """Test fetching a non-existent LLM call."""
    fake_id = uuid4()
    result = get_llm_call_by_id(db, fake_id)
    assert result is None


def test_get_llm_calls_by_job_id(
    db: Session,
    test_job,
    test_project: Project,
    test_organization: Organization,
    text_config_blob: ConfigBlob,
) -> None:
    """Test fetching all LLM calls for a job."""
    # Create multiple LLM calls for the same job
    for i in range(3):
        request = LLMCallRequest(
            query=QueryParams(input=f"Test input {i}"),
            config=LLMCallConfig(blob=text_config_blob),
        )
        create_llm_call(
            db,
            request=request,
            job_id=test_job.id,
            project_id=test_project.id,
            organization_id=test_organization.id,
            resolved_config=text_config_blob,
            original_provider="openai",
        )

    llm_calls = get_llm_calls_by_job_id(db, test_job.id, test_project.id)
    assert len(llm_calls) == 3


def test_get_llm_calls_by_job_id_empty(db: Session, test_project: Project) -> None:
    """Test fetching LLM calls for a job with no calls."""
    fake_job_id = uuid4()

    llm_calls = get_llm_calls_by_job_id(db, fake_job_id, test_project.id)
    assert llm_calls == []


def test_update_llm_call_response(
    db: Session,
    test_job,
    test_project: Project,
    test_organization: Organization,
    text_config_blob: ConfigBlob,
) -> None:
    """Test updating an LLM call with response data."""
    request = LLMCallRequest(
        query=QueryParams(input="Test input"),
        config=LLMCallConfig(blob=text_config_blob),
    )

    created = create_llm_call(
        db,
        request=request,
        job_id=test_job.id,
        project_id=test_project.id,
        organization_id=test_organization.id,
        resolved_config=text_config_blob,
        original_provider="openai",
    )

    # Update with response data
    content = {"text": "This is the response"}
    usage = {
        "input_tokens": 10,
        "output_tokens": 20,
        "total_tokens": 30,
        "reasoning_tokens": None,
    }

    updated = update_llm_call_response(
        db,
        llm_call_id=created.id,
        provider_response_id="resp_123456",
        content=content,
        usage=usage,
        conversation_id="conv_abc",
    )

    assert updated.provider_response_id == "resp_123456"
    assert updated.content == content
    assert updated.usage == usage
    assert updated.conversation_id == "conv_abc"


def test_update_llm_call_response_partial(
    db: Session,
    test_job,
    test_project: Project,
    test_organization: Organization,
    text_config_blob: ConfigBlob,
) -> None:
    """Test partial update of an LLM call response."""
    request = LLMCallRequest(
        query=QueryParams(input="Test input"),
        config=LLMCallConfig(blob=text_config_blob),
    )

    created = create_llm_call(
        db,
        request=request,
        job_id=test_job.id,
        project_id=test_project.id,
        organization_id=test_organization.id,
        resolved_config=text_config_blob,
        original_provider="openai",
    )

    # Only update provider_response_id
    updated = update_llm_call_response(
        db,
        llm_call_id=created.id,
        provider_response_id="resp_partial",
    )

    assert updated.provider_response_id == "resp_partial"
    assert updated.content is None  # Should remain None
    assert updated.usage is None  # Should remain None


def test_update_llm_call_response_not_found(db: Session) -> None:
    """Test updating a non-existent LLM call."""
    fake_id = uuid4()

    with pytest.raises(ValueError, match=str(fake_id)):
        update_llm_call_response(
            db,
            llm_call_id=fake_id,
            provider_response_id="resp_123",
        )


def test_update_llm_call_response_with_audio_content(
    db: Session,
    test_job,
    test_project: Project,
    test_organization: Organization,
    tts_config_blob: ConfigBlob,
) -> None:
    """Test updating LLM call with audio content calculates size."""

    request = LLMCallRequest(
        query=QueryParams(input="Test input"),
        config=LLMCallConfig(blob=tts_config_blob),
    )

    created = create_llm_call(
        db,
        request=request,
        job_id=test_job.id,
        project_id=test_project.id,
        organization_id=test_organization.id,
        resolved_config=tts_config_blob,
        original_provider="openai",
    )

    # Create valid audio content with base64 data
    audio_bytes = b"fake audio data for testing"
    audio_base64 = base64.b64encode(audio_bytes).decode("utf-8")

    audio_content = {
        "type": "audio",
        "content": {
            "format": "base64",
            "value": audio_base64,
            "mime_type": "audio/mp3",
        },
    }

    updated = update_llm_call_response(
        db,
        llm_call_id=created.id,
        content=audio_content,
    )

    # Verify audio size was calculated and added
    assert updated.content is not None
    assert updated.content["audio_size_bytes"] == len(audio_bytes)


def test_update_llm_call_response_with_invalid_audio_base64(
    db: Session,
    test_job,
    test_project: Project,
    test_organization: Organization,
    tts_config_blob: ConfigBlob,
) -> None:
    """Test updating LLM call with invalid audio base64 logs warning but continues."""
    request = LLMCallRequest(
        query=QueryParams(input="Test input"),
        config=LLMCallConfig(blob=tts_config_blob),
    )

    created = create_llm_call(
        db,
        request=request,
        job_id=test_job.id,
        project_id=test_project.id,
        organization_id=test_organization.id,
        resolved_config=tts_config_blob,
        original_provider="openai",
    )

    # Invalid base64 data
    audio_content = {
        "type": "audio",
        "content": {
            "format": "base64",
            "value": "not-valid-base64!!!",
            "mime_type": "audio/mp3",
        },
    }

    # Should not raise error, just log warning
    updated = update_llm_call_response(
        db,
        llm_call_id=created.id,
        content=audio_content,
    )

    # Content should still be updated, just without audio_size_bytes
    assert updated.content is not None
    assert updated.content["type"] == "audio"
    assert "audio_size_bytes" not in updated.content


def test_update_llm_call_response_with_text_content_no_size_calculation(
    db: Session,
    test_job,
    test_project: Project,
    test_organization: Organization,
    text_config_blob: ConfigBlob,
) -> None:
    """Test updating LLM call with text content does not calculate audio size."""
    request = LLMCallRequest(
        query=QueryParams(input="Test input"),
        config=LLMCallConfig(blob=text_config_blob),
    )

    created = create_llm_call(
        db,
        request=request,
        job_id=test_job.id,
        project_id=test_project.id,
        organization_id=test_organization.id,
        resolved_config=text_config_blob,
        original_provider="openai",
    )

    text_content = {
        "type": "text",
        "content": {
            "value": "This is a text response",
        },
    }

    updated = update_llm_call_response(
        db,
        llm_call_id=created.id,
        content=text_content,
    )

    # Should not have audio_size_bytes
    assert updated.content is not None
    assert "audio_size_bytes" not in updated.content


def test_update_llm_call_input_overwrites_with_s3_uri(
    db: Session,
    test_job,
    test_project: Project,
    test_organization: Organization,
    stt_config_blob: ConfigBlob,
) -> None:
    """Test that update_llm_call_input replaces input with an S3 URI."""
    request = LLMCallRequest(
        query=QueryParams(input="/tmp/audio_original.wav"),
        config=LLMCallConfig(blob=stt_config_blob),
    )

    created = create_llm_call(
        db,
        request=request,
        job_id=test_job.id,
        project_id=test_project.id,
        organization_id=test_organization.id,
        resolved_config=stt_config_blob,
        original_provider="openai",
    )

    original_updated_at = created.updated_at
    s3_uri = "s3://bucket/audio/abc123.wav"

    update_llm_call_input(db, created.id, s3_uri)

    refreshed = get_llm_call_by_id(db, created.id)
    assert refreshed.input == s3_uri
    assert refreshed.updated_at > original_updated_at


def test_update_llm_call_input_noop_for_missing_id(db: Session) -> None:
    """Test that update_llm_call_input silently returns when the ID doesn't exist."""
    fake_id = uuid4()
    # Should not raise — just logs a warning and returns None
    update_llm_call_input(db, fake_id, "s3://bucket/does-not-matter.wav")
