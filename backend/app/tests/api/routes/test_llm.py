import pytest
from uuid import uuid4
from unittest.mock import MagicMock, patch

from sqlmodel import Session
from fastapi.testclient import TestClient

from app.core.telemetry.constants import (
    CALLBACK_ENABLED,
    JOB_ID,
    TENANT_ORG_ID,
    TENANT_PROJECT_ID,
)
from app.crud import JobCrud
from app.models import Job, JobStatus, JobType, JobUpdate
from app.models.config.config import ConfigTag
from app.models.llm.response import LLMCallResponse
from app.models.llm.request import (
    LLMCallConfig,
    ConfigBlob,
    NativeCompletionConfig,
    QueryParams,
    build_kaapi_completion_config,
)
from app.models.llm import LLMCallRequest
from app.tests.utils.auth import TestAuthContext
from app.tests.utils.test_data import build_decision_config_blob, create_test_config
from app.tests.utils.llm import (
    create_decision_call_with_response,
    create_llm_job,
    create_llm_call_with_response,
    create_llm_call_with_audio_uri_response,
)
from app.tests.utils.test_data import OPENAI_DEFAULT_MODEL


@pytest.fixture
def llm_job(db: Session) -> Job:
    return create_llm_job(db)


@pytest.fixture
def llm_response_in_db(
    db: Session, llm_job: Job, user_api_key: TestAuthContext
) -> LLMCallResponse:
    return create_llm_call_with_response(
        db,
        job_id=llm_job.id,
        project_id=user_api_key.project_id,
        organization_id=user_api_key.organization_id,
    )


def test_llm_call_success(
    client: TestClient, user_api_key_header: dict[str, str]
) -> None:
    """Test successful LLM call with mocked start_llm_job."""
    with patch("app.services.llm.jobs.start_llm_job") as mock_start_job:
        mock_start_job.return_value = "test-task-id"

        payload = LLMCallRequest(
            query=QueryParams(input="What is the capital of France?"),
            config=LLMCallConfig(
                blob=ConfigBlob(
                    completion=NativeCompletionConfig(
                        provider="openai-native",
                        type="text",
                        params={
                            "model": "gpt-4",
                            "temperature": 0.7,
                        },
                    )
                )
            ),
            callback_url="https://example.com/callback",
        )

        response = client.post(
            "api/v1/llm/call",
            json=payload.model_dump(mode="json"),
            headers=user_api_key_header,
        )

        assert response.status_code == 200
        response_data = response.json()

        assert response_data["success"] is True
        assert "response is being generated" in response_data["data"]["message"]

        mock_start_job.assert_called_once()


def test_llm_call_rejected_callback_url_returns_422(
    client: TestClient, user_api_key_header: dict[str, str]
) -> None:
    with patch("app.services.llm.jobs.start_llm_job") as mock_start_job:
        response = client.post(
            "api/v1/llm/call",
            json={
                "query": {"input": "Hi"},
                "config": {
                    "blob": {
                        "completion": {
                            "provider": "openai-native",
                            "type": "text",
                            "params": {"model": "gpt-4"},
                        }
                    }
                },
                "callback_url": "http://example.com/callback",
            },
            headers=user_api_key_header,
        )

    assert response.status_code == 422
    body = response.json()
    assert body["success"] is False
    assert body["error"].startswith("invalid_callback_url: Only HTTPS URLs")
    mock_start_job.assert_not_called()


def test_llm_call_with_kaapi_config(
    client: TestClient, user_api_key_header: dict[str, str]
) -> None:
    """Test LLM call with Kaapi abstracted config."""
    with patch("app.services.llm.jobs.start_llm_job") as mock_start_job:
        mock_start_job.return_value = "test-task-id"

        payload = LLMCallRequest(
            query=QueryParams(input="Explain quantum computing"),
            config=LLMCallConfig(
                blob=ConfigBlob(
                    completion=build_kaapi_completion_config(
                        provider="openai",
                        type="text",
                        params={
                            "model": OPENAI_DEFAULT_MODEL,
                            "instructions": "You are a physics expert",
                            "temperature": 0.5,
                        },
                    )
                )
            ),
        )

        response = client.post(
            "api/v1/llm/call",
            json=payload.model_dump(mode="json"),
            headers=user_api_key_header,
        )

        assert response.status_code == 200
        response_data = response.json()
        assert response_data["success"] is True
        mock_start_job.assert_called_once()


def test_llm_call_with_native_config(
    client: TestClient, user_api_key_header: dict[str, str]
) -> None:
    """Test LLM call with native OpenAI config (pass-through mode)."""
    with patch("app.services.llm.jobs.start_llm_job") as mock_start_job:
        mock_start_job.return_value = "test-task-id"

        payload = LLMCallRequest(
            query=QueryParams(input="Native API call test"),
            config=LLMCallConfig(
                blob=ConfigBlob(
                    completion=NativeCompletionConfig(
                        provider="openai-native",
                        type="text",
                        params={
                            "model": "gpt-4",
                            "temperature": 0.9,
                            "max_tokens": 500,
                            "top_p": 1.0,
                        },
                    )
                )
            ),
        )

        response = client.post(
            "api/v1/llm/call",
            json=payload.model_dump(mode="json"),
            headers=user_api_key_header,
        )

        assert response.status_code == 200
        response_data = response.json()
        assert response_data["success"] is True
        mock_start_job.assert_called_once()


def test_llm_call_missing_config(
    client: TestClient, user_api_key_header: dict[str, str]
) -> None:
    """Test LLM call with missing config fails validation."""
    payload = {
        "query": {"input": "Test query"},
        # Missing config field
    }

    response = client.post(
        "api/v1/llm/call",
        json=payload,
        headers=user_api_key_header,
    )

    assert response.status_code == 422


def test_llm_call_invalid_provider(
    client: TestClient, user_api_key_header: dict[str, str]
) -> None:
    """Test LLM call with invalid provider type."""
    payload = {
        "query": {"input": "Test query"},
        "config": {
            "blob": {
                "completion": {
                    "provider": "invalid-provider",
                    "params": {"model": "gpt-4"},
                }
            }
        },
    }

    response = client.post(
        "api/v1/llm/call",
        json=payload,
        headers=user_api_key_header,
    )

    assert response.status_code == 422


def test_llm_call_success_with_guardrails(
    client: TestClient,
    user_api_key_header: dict[str, str],
) -> None:
    """Test successful LLM call when guardrails are enabled (no validators)."""

    with patch("app.services.llm.jobs.start_llm_job") as mock_start_job:
        mock_start_job.return_value = "test-task-id"

        payload = LLMCallRequest(
            query=QueryParams(input="What is the capital of France?"),
            config=LLMCallConfig(
                blob=ConfigBlob(
                    completion=NativeCompletionConfig(
                        provider="openai-native",
                        type="text",
                        params={
                            "model": OPENAI_DEFAULT_MODEL,
                            "temperature": 0.7,
                        },
                    )
                )
            ),
            callback_url="https://example.com/callback",
        )

        response = client.post(
            "/api/v1/llm/call",
            json=payload.model_dump(mode="json"),
            headers=user_api_key_header,
        )

        assert response.status_code == 200

        body = response.json()
        assert body["success"] is True
        assert "response is being generated" in body["data"]["message"]

        mock_start_job.assert_called_once()


def test_llm_call_guardrails_bypassed_still_succeeds(
    client: TestClient,
    user_api_key_header: dict[str, str],
) -> None:
    """If guardrails service is unavailable (bypassed), request should still succeed."""

    with patch("app.services.llm.jobs.start_llm_job") as mock_start_job:
        mock_start_job.return_value = "test-task-id"

        payload = LLMCallRequest(
            query=QueryParams(input="What is the capital of France?"),
            config=LLMCallConfig(
                blob=ConfigBlob(
                    completion=NativeCompletionConfig(
                        provider="openai-native",
                        type="text",
                        params={
                            "model": "gpt-4",
                            "temperature": 0.7,
                        },
                    )
                )
            ),
            callback_url="https://example.com/callback",
        )

        response = client.post(
            "/api/v1/llm/call",
            json=payload.model_dump(mode="json"),
            headers=user_api_key_header,
        )

        assert response.status_code == 200

        body = response.json()
        assert body["success"] is True
        assert "response is being generated" in body["data"]["message"]

        mock_start_job.assert_called_once()


def test_get_llm_call_pending(
    client: TestClient,
    user_api_key_header: dict[str, str],
    llm_job,
) -> None:
    """Job in PENDING state returns status with no llm_response."""
    response = client.get(
        f"/api/v1/llm/call/{llm_job.id}",
        headers=user_api_key_header,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["job_id"] == str(llm_job.id)
    assert body["data"]["status"] == "PENDING"
    assert body["data"]["llm_response"] is None


def test_get_llm_call_success(
    client: TestClient,
    db: Session,
    user_api_key_header: dict[str, str],
    llm_response_in_db: LLMCallResponse,
) -> None:
    """Job in SUCCESS state returns full llm_response with usage."""

    JobCrud(db).update(llm_response_in_db.job_id, JobUpdate(status=JobStatus.SUCCESS))

    response = client.get(
        f"/api/v1/llm/call/{llm_response_in_db.job_id}",
        headers=user_api_key_header,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    data = body["data"]
    assert data["status"] == "SUCCESS"
    assert data["llm_response"] is not None
    assert data["llm_response"]["response"]["provider_response_id"] == "resp_abc123"
    assert data["llm_response"]["response"]["provider"] == "openai"
    assert data["llm_response"]["usage"]["input_tokens"] == 10
    assert data["llm_response"]["usage"]["output_tokens"] == 5
    assert data["llm_response"]["usage"]["total_tokens"] == 15


def test_get_llm_call_failed(
    client: TestClient,
    db: Session,
    user_api_key_header: dict[str, str],
    llm_job,
) -> None:
    JobCrud(db).update(
        llm_job.id,
        JobUpdate(status=JobStatus.FAILED, error_message="Provider timeout"),
    )

    response = client.get(
        f"/api/v1/llm/call/{llm_job.id}",
        headers=user_api_key_header,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["status"] == "FAILED"
    assert body["data"]["error_message"] == "Provider timeout"
    assert body["data"]["llm_response"] is None


def test_get_llm_call_not_found(
    client: TestClient,
    user_api_key_header: dict[str, str],
) -> None:
    """Non-existent job_id returns 404."""

    response = client.get(
        f"/api/v1/llm/call/{uuid4()}",
        headers=user_api_key_header,
    )

    assert response.status_code == 404


@pytest.fixture
def llm_audio_uri_job(db: Session, user_api_key: TestAuthContext) -> Job:
    job = create_llm_job(db)
    create_llm_call_with_audio_uri_response(
        db,
        job_id=job.id,
        project_id=user_api_key.project_id,
        organization_id=user_api_key.organization_id,
    )
    return job


def test_get_llm_call_audio_uri_swapped_to_presigned_url(
    client: TestClient,
    db: Session,
    user_api_key_header: dict[str, str],
    llm_audio_uri_job: Job,
) -> None:
    """Audio content stored with format='uri' is served as format='url' with a presigned URL."""
    presigned = (
        "https://s3.amazonaws.com/kaapi-bucket/audio/output.wav?X-Amz-Signature=abc"
    )
    JobCrud(db).update(llm_audio_uri_job.id, JobUpdate(status=JobStatus.SUCCESS))

    with patch("app.api.routes.llm.get_cloud_storage") as mock_storage:
        mock_storage.return_value.get_signed_url.return_value = presigned

        response = client.get(
            f"/api/v1/llm/call/{llm_audio_uri_job.id}",
            headers=user_api_key_header,
        )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    audio = body["data"]["llm_response"]["response"]["output"]["content"]
    assert audio["format"] == "url"
    assert audio["value"] == presigned


def test_get_llm_call_audio_uri_presigned_failure_returns_empty_value(
    client: TestClient,
    db: Session,
    user_api_key_header: dict[str, str],
    llm_audio_uri_job: Job,
) -> None:
    """When presigned URL generation fails, format is still 'url' and value is empty string."""
    JobCrud(db).update(llm_audio_uri_job.id, JobUpdate(status=JobStatus.SUCCESS))

    with patch("app.api.routes.llm.get_cloud_storage") as mock_storage:
        mock_storage.return_value.get_signed_url.side_effect = Exception(
            "S3 unavailable"
        )

        response = client.get(
            f"/api/v1/llm/call/{llm_audio_uri_job.id}",
            headers=user_api_key_header,
        )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    audio = body["data"]["llm_response"]["response"]["output"]["content"]
    assert audio["format"] == "url"
    assert audio["value"] == ""


def test_llm_call_sets_tenant_and_job_span_attributes(
    client: TestClient,
    user_api_key_header: dict[str, str],
    user_api_key: TestAuthContext,
) -> None:
    span = MagicMock()
    span.is_recording.return_value = True
    payload = LLMCallRequest(
        query=QueryParams(input="hi"),
        config=LLMCallConfig(
            blob=ConfigBlob(
                completion=NativeCompletionConfig(
                    provider="openai-native", type="text", params={"model": "gpt-4"}
                )
            )
        ),
        callback_url="https://example.com/callback",
    )

    with (
        patch("app.services.llm.jobs.start_llm_job", return_value="task-id"),
        patch("app.api.routes.llm.trace.get_current_span", return_value=span),
    ):
        response = client.post(
            "api/v1/llm/call",
            json=payload.model_dump(mode="json"),
            headers=user_api_key_header,
        )

    assert response.status_code == 200
    job_id = response.json()["data"]["job_id"]
    span.set_attribute.assert_any_call(TENANT_PROJECT_ID, str(user_api_key.project_id))
    span.set_attribute.assert_any_call(TENANT_ORG_ID, str(user_api_key.organization_id))
    span.set_attribute.assert_any_call(CALLBACK_ENABLED, True)
    span.set_attribute.assert_any_call(JOB_ID, job_id)


PHOTO_INPUT = {
    "type": "image",
    "content": {
        "format": "url",
        "value": "https://example.com/media/classroom-photo.jpg",
        "mime_type": "image/jpeg",
    },
}


class TestDecisionCall:
    @pytest.fixture
    def decision_config(self, db: Session, user_api_key: TestAuthContext):
        return create_test_config(
            db,
            project_id=user_api_key.project_id,
            config_blob=build_decision_config_blob(),
            tag=ConfigTag.DECISION,
        )

    @pytest.fixture
    def default_config(self, db: Session, user_api_key: TestAuthContext):
        return create_test_config(db, project_id=user_api_key.project_id)

    @pytest.fixture
    def mock_schedule(self):
        with patch("app.services.llm.jobs.start_llm_job") as mock_start_llm_job:
            mock_start_llm_job.return_value = "test-task-id"
            yield mock_start_llm_job

    def _post(self, client, headers, config: dict, query_input=PHOTO_INPUT, **extra):
        return client.post(
            "api/v1/decisions/call",
            json={"query": {"input": query_input}, "config": config, **extra},
            headers=headers,
        )

    def test_stored_decision_config_creates_a_decision_job(
        self,
        client,
        db,
        user_api_key,
        user_api_key_header,
        decision_config,
        mock_schedule,
    ):
        response = self._post(
            client,
            user_api_key_header,
            {"id": str(decision_config.id), "version": 1},
            callback_url="https://example.com/webhooks/decision",
        )

        assert response.status_code == 200, response.text
        data = response.json()["data"]
        assert data["status"] == "PENDING"
        assert "decision is being generated" in data["message"]
        job = JobCrud(db).get(job_id=data["job_id"], project_id=user_api_key.project_id)
        assert job is not None and job.job_type == JobType.DECISION
        assert mock_schedule.call_args.kwargs["resource_type"] == "DECISION"

    def test_inline_decision_blob_is_accepted(
        self, client, user_api_key_header, mock_schedule
    ):
        blob = build_decision_config_blob(
            provider="google-aistudio",
            model="gemini-decision-1",
            decision_type="noul",
        ).model_dump(mode="json")

        response = self._post(client, user_api_key_header, {"blob": blob})

        assert response.status_code == 200, response.text
        mock_schedule.assert_called_once()

    def test_default_config_is_rejected_before_a_job_is_created(
        self, client, user_api_key_header, default_config, mock_schedule
    ):
        response = self._post(
            client, user_api_key_header, {"id": str(default_config.id), "version": 1}
        )

        assert response.status_code == 422
        assert "runs only 'DECISION' configs" in response.json()["error"]
        mock_schedule.assert_not_called()

    def test_text_blob_is_rejected(self, client, user_api_key_header, mock_schedule):
        blob = {
            "completion": {
                "provider": "openai",
                "type": "text",
                "params": {"model": OPENAI_DEFAULT_MODEL},
            }
        }

        response = self._post(client, user_api_key_header, {"blob": blob})

        assert response.status_code == 422
        mock_schedule.assert_not_called()

    def test_missing_config_is_404(self, client, user_api_key_header, mock_schedule):
        response = self._post(
            client, user_api_key_header, {"id": str(uuid4()), "version": 1}
        )

        assert response.status_code == 404
        mock_schedule.assert_not_called()

    def test_missing_version_is_404(
        self, client, user_api_key_header, decision_config, mock_schedule
    ):
        response = self._post(
            client, user_api_key_header, {"id": str(decision_config.id), "version": 99}
        )

        assert response.status_code == 404
        mock_schedule.assert_not_called()

    @pytest.mark.parametrize(
        "query",
        [
            {"input": "Students in class.", "conversation": {"auto_create": True}},
            {"input": {"type": "image", "content": [PHOTO_INPUT["content"]] * 5}},
            {"input": []},
        ],
        ids=["conversation", "five_images", "empty_list"],
    )
    def test_invalid_query_is_422(
        self, client, user_api_key_header, decision_config, mock_schedule, query
    ):
        response = client.post(
            "api/v1/decisions/call",
            json={
                "query": query,
                "config": {"id": str(decision_config.id), "version": 1},
            },
            headers=user_api_key_header,
        )

        assert response.status_code == 422
        mock_schedule.assert_not_called()


class TestLLMCallRejectsDecisionConfigs:
    def test_decision_config_is_rejected(
        self, client, db, user_api_key, user_api_key_header
    ):
        config = create_test_config(
            db,
            project_id=user_api_key.project_id,
            config_blob=build_decision_config_blob(),
            tag=ConfigTag.DECISION,
        )

        with patch("app.services.llm.jobs.start_llm_job") as mock_start_llm_job:
            response = client.post(
                "api/v1/llm/call",
                json={
                    "query": {"input": "hi"},
                    "config": {"id": str(config.id), "version": 1},
                },
                headers=user_api_key_header,
            )

        assert response.status_code == 422
        assert "runs only 'default' configs" in response.json()["error"]
        mock_start_llm_job.assert_not_called()

    def test_decision_blob_is_rejected(self, client, user_api_key_header):
        blob = build_decision_config_blob().model_dump(mode="json")

        with patch("app.services.llm.jobs.start_llm_job") as mock_start_llm_job:
            response = client.post(
                "api/v1/llm/call",
                json={"query": {"input": "hi"}, "config": {"blob": blob}},
                headers=user_api_key_header,
            )

        assert response.status_code == 422
        mock_start_llm_job.assert_not_called()


class TestGetDecisionCall:
    @pytest.fixture
    def decision_job(self, db: Session, user_api_key: TestAuthContext) -> Job:
        job = create_decision_call_with_response(
            db,
            project_id=user_api_key.project_id,
            organization_id=user_api_key.organization_id,
        )
        JobCrud(db).update(job.id, JobUpdate(status=JobStatus.SUCCESS))
        return job

    def test_returns_the_decision(self, client, user_api_key_header, decision_job):
        response = client.get(
            f"/api/v1/decisions/call/{decision_job.id}", headers=user_api_key_header
        )

        assert response.status_code == 200, response.text
        data = response.json()["data"]
        assert data["status"] == "SUCCESS"
        output = data["llm_response"]["response"]["output"]
        assert output["type"] == "decision"
        assert output["content"]["choice"] == "watching video"
        assert output["content"]["probabilities"]["watching video"] == 0.94

    def test_decision_job_is_not_visible_on_llm_call(
        self, client, user_api_key_header, decision_job
    ):
        response = client.get(
            f"/api/v1/llm/call/{decision_job.id}", headers=user_api_key_header
        )

        assert response.status_code == 404

    def test_llm_job_is_not_visible_on_decision_call(
        self, client, user_api_key_header, llm_job
    ):
        response = client.get(
            f"/api/v1/decisions/call/{llm_job.id}", headers=user_api_key_header
        )

        assert response.status_code == 404
