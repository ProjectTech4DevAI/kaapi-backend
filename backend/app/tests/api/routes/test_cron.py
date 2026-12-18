from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.api.routes import cron
from app.core.config import settings
from app.models.llm.response import LlmCallRedactionResult
from app.tests.utils.auth import TestAuthContext


def test_evaluation_cron_job_success(
    client: TestClient,
    superuser_api_key: TestAuthContext,
) -> None:
    """Test successful cron job execution."""
    mock_result = {
        "status": "success",
        "total_processed": 5,
        "total_failed": 0,
        "total_still_processing": 1,
        "results": [
            {
                "run_id": 1,
                "run_name": "test_run",
                "action": "processed",
            }
        ],
    }

    with (
        patch(
            "app.api.routes.cron.process_all_pending_evaluations",
            new=AsyncMock(return_value=mock_result),
        ),
        patch(
            "app.crud.assessment.cron.poll_all_pending_assessment_evaluations",
            new=AsyncMock(
                return_value={"processed": 0, "failed": 0, "still_processing": 0}
            ),
        ),
    ):
        response = client.get(
            f"{settings.API_V1_STR}/cron/evaluations",
            headers={"X-API-KEY": superuser_api_key.key},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["total_processed"] == 5
    assert data["total_failed"] == 0
    assert data["total_still_processing"] == 1


def test_evaluation_cron_job_no_pending(
    client: TestClient,
    superuser_api_key: TestAuthContext,
) -> None:
    """Test cron job when no pending evaluations exist."""
    mock_result = {
        "status": "success",
        "total_processed": 0,
        "total_failed": 0,
        "total_still_processing": 0,
        "results": [],
    }

    with (
        patch(
            "app.api.routes.cron.process_all_pending_evaluations",
            new=AsyncMock(return_value=mock_result),
        ),
        patch(
            "app.crud.assessment.cron.poll_all_pending_assessment_evaluations",
            new=AsyncMock(
                return_value={"processed": 0, "failed": 0, "still_processing": 0}
            ),
        ),
    ):
        response = client.get(
            f"{settings.API_V1_STR}/cron/evaluations",
            headers={"X-API-KEY": superuser_api_key.key},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["total_processed"] == 0


def test_evaluation_cron_job_with_failures(
    client: TestClient,
    superuser_api_key: TestAuthContext,
) -> None:
    """Test cron job execution with some failed evaluations."""
    mock_result = {
        "status": "success",
        "total_processed": 3,
        "total_failed": 2,
        "total_still_processing": 0,
        "results": [
            {
                "run_id": 1,
                "run_name": "test_run",
                "action": "failed",
                "error": "Check failed",
            }
        ],
    }

    with (
        patch(
            "app.api.routes.cron.process_all_pending_evaluations",
            new=AsyncMock(return_value=mock_result),
        ),
        patch(
            "app.crud.assessment.cron.poll_all_pending_assessment_evaluations",
            new=AsyncMock(
                return_value={"processed": 0, "failed": 0, "still_processing": 0}
            ),
        ),
    ):
        response = client.get(
            f"{settings.API_V1_STR}/cron/evaluations",
            headers={"X-API-KEY": superuser_api_key.key},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["total_failed"] == 2
    assert data["total_processed"] == 3


def test_evaluation_cron_job_merges_assessment_totals(
    client: TestClient,
    superuser_api_key: TestAuthContext,
) -> None:
    """Test cron job aggregates standard + assessment poll totals."""
    mock_result = {
        "status": "success",
        "total_processed": 2,
        "total_failed": 1,
        "total_still_processing": 3,
        "results": [],
    }
    assessment_result = {"processed": 4, "failed": 2, "still_processing": 1}

    with (
        patch(
            "app.api.routes.cron.process_all_pending_evaluations",
            new=AsyncMock(return_value=mock_result),
        ),
        patch(
            "app.crud.assessment.cron.poll_all_pending_assessment_evaluations",
            new=AsyncMock(return_value=assessment_result),
        ),
    ):
        response = client.get(
            f"{settings.API_V1_STR}/cron/evaluations",
            headers={"X-API-KEY": superuser_api_key.key},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["total_processed"] == 6
    assert data["total_failed"] == 3
    assert data["total_still_processing"] == 4
    assert data["assessment"] == assessment_result


def test_evaluation_cron_job_assessment_polling_failure(
    client: TestClient,
    superuser_api_key: TestAuthContext,
) -> None:
    """Test cron keeps response successful when assessment polling fails."""
    mock_result = {
        "status": "success",
        "total_processed": 3,
        "total_failed": 0,
        "total_still_processing": 2,
        "results": [],
    }

    with (
        patch(
            "app.api.routes.cron.process_all_pending_evaluations",
            new=AsyncMock(return_value=mock_result),
        ),
        patch(
            "app.crud.assessment.cron.poll_all_pending_assessment_evaluations",
            new=AsyncMock(side_effect=RuntimeError("assessment poll failure")),
        ),
    ):
        response = client.get(
            f"{settings.API_V1_STR}/cron/evaluations",
            headers={"X-API-KEY": superuser_api_key.key},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["total_processed"] == 3
    assert data["total_failed"] == 0
    assert data["total_still_processing"] == 2
    assert data["assessment_error"] == "Assessment polling failed"


def test_evaluation_cron_job_requires_superuser(
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test that non-superuser cannot access cron endpoint."""
    response = client.get(
        f"{settings.API_V1_STR}/cron/evaluations",
        headers={"X-API-KEY": user_api_key.key},
    )

    assert response.status_code == 403
    response_data = response.json()
    assert "Insufficient permissions" in response_data["error"]
    assert "superuser" in response_data["error"].lower()


def test_pending_jobs_cron_job_success(
    client: TestClient,
    superuser_api_key: TestAuthContext,
) -> None:
    """Test successful pending jobs monitor cron execution."""
    mock_result = {
        "status": "ok",
        "checked_at": "2026-05-13T00:00:00",
        "total_stale_pending": 2,
        "tables": [
            {
                "table": "job",
                "status": "PENDING",
                "threshold_minutes": 15,
                "stale_count": 2,
                "oldest_age_seconds": 1200,
                "groups": [],
            }
        ],
    }

    with patch(
        "app.api.routes.cron.monitor_pending_jobs",
        return_value=mock_result,
    ) as monitor:
        response = client.get(
            f"{settings.API_V1_STR}/cron/pending-jobs",
            headers={"X-API-KEY": superuser_api_key.key},
        )

    assert response.status_code == 200
    assert response.json() == mock_result
    monitor.assert_called_once()


def test_pending_jobs_cron_job_requires_superuser(
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test that non-superuser cannot access pending jobs cron endpoint."""
    response = client.get(
        f"{settings.API_V1_STR}/cron/pending-jobs",
        headers={"X-API-KEY": user_api_key.key},
    )

    assert response.status_code == 403
    response_data = response.json()
    assert "Insufficient permissions" in response_data["error"]
    assert "superuser" in response_data["error"].lower()


def test_daily_stats_cron_job_success(
    client: TestClient,
    superuser_api_key: TestAuthContext,
) -> None:
    """Returns the collected stats and posts them to Discord."""
    stats = {
        "LLM Calls": [
            {"organization": "Acme", "project": "Alpha", "calls_24h": 1, "calls_7d": 2}
        ],
    }
    with (
        patch("app.api.routes.cron.get_daily_stats", return_value=stats),
        patch("app.api.routes.cron.post_to_discord") as post,
    ):
        response = client.get(
            f"{settings.API_V1_STR}/cron/daily-stats",
            headers={"X-API-KEY": superuser_api_key.key},
        )

    assert response.status_code == 200
    assert response.json() == stats
    post.assert_called_once()  # no webhook sections present -> single message


def test_daily_stats_cron_job_posts_webhook_sections_as_separate_message(
    client: TestClient,
    superuser_api_key: TestAuthContext,
) -> None:
    """Webhook stats are a distinct Discord message from the rest of the digest."""
    stats = {
        "LLM Calls": [
            {"organization": "Acme", "project": "Alpha", "calls_24h": 1, "calls_7d": 2}
        ],
        "Webhook Summary": [{"sent": 1, "rejected": 0, "failed": 0}],
    }
    with (
        patch("app.api.routes.cron.get_daily_stats", return_value=stats),
        patch("app.api.routes.cron.post_to_discord") as post,
    ):
        response = client.get(
            f"{settings.API_V1_STR}/cron/daily-stats",
            headers={"X-API-KEY": superuser_api_key.key},
        )

    assert response.status_code == 200
    assert post.call_count == 2
    first_fields, second_fields = (call.args[0] for call in post.call_args_list)
    assert [f["name"] for f in first_fields] == ["LLM Calls"]
    assert [f["name"] for f in second_fields] == ["Webhook Summary"]


def test_daily_stats_cron_job_requires_superuser(
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Non-superuser cannot access the daily stats cron endpoint."""
    response = client.get(
        f"{settings.API_V1_STR}/cron/daily-stats",
        headers={"X-API-KEY": user_api_key.key},
    )

    assert response.status_code == 403


def test_daily_stats_cron_job_captures_and_reraises_on_error() -> None:
    """On failure the job reports to Sentry and re-raises."""
    with (
        patch(
            "app.api.routes.cron.get_daily_stats",
            side_effect=RuntimeError("boom"),
        ),
        patch("app.api.routes.cron.sentry_sdk") as sentry,
    ):
        with pytest.raises(RuntimeError):
            cron.daily_stats_cron_job(session=MagicMock())

    sentry.capture_exception.assert_called_once()


def test_llm_call_retention_cron_job_success(
    client: TestClient,
    superuser_api_key: TestAuthContext,
) -> None:
    """Returns the redaction summary produced by the retention service."""
    result = LlmCallRedactionResult(
        rows_redacted=4137,
        cutoff=datetime(2026, 2, 22, 12, 0, 0),
    )
    with patch(
        "app.api.routes.cron.redact_aged_llm_calls",
        return_value=result,
    ) as redact:
        response = client.get(
            f"{settings.API_V1_STR}/cron/llm-call-retention",
            headers={"X-API-KEY": superuser_api_key.key},
        )

    assert response.status_code == 200
    assert response.json() == {
        "rows_redacted": 4137,
        "cutoff": "2026-02-22T12:00:00",
    }
    redact.assert_called_once()


def test_llm_call_retention_cron_job_requires_superuser(
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Non-superuser cannot access the llm_call retention cron endpoint."""
    response = client.get(
        f"{settings.API_V1_STR}/cron/llm-call-retention",
        headers={"X-API-KEY": user_api_key.key},
    )

    assert response.status_code == 403
    assert "Insufficient permissions" in response.json()["error"]


def test_llm_call_retention_cron_job_logs_and_reraises_on_error() -> None:
    """On failure the job logs the error (Sentry picks it up) and re-raises."""
    with (
        patch(
            "app.api.routes.cron.redact_aged_llm_calls",
            side_effect=RuntimeError("boom"),
        ),
        patch("app.api.routes.cron.logger") as logger,
    ):
        with pytest.raises(RuntimeError):
            cron.llm_call_retention_cron_job(session=MagicMock())

    logger.error.assert_called_once()


def test_evaluation_cron_job_not_in_schema(
    client: TestClient,
) -> None:
    """Test that cron endpoint is not included in OpenAPI schema."""
    response = client.get(f"{settings.API_V1_STR}/openapi.json")
    assert response.status_code == 200

    openapi_schema = response.json()
    paths = openapi_schema.get("paths", {})

    # Endpoint should not be in the schema due to include_in_schema=False
    assert f"{settings.API_V1_STR}/cron/evaluations" not in paths
    assert f"{settings.API_V1_STR}/cron/pending-jobs" not in paths
    assert f"{settings.API_V1_STR}/cron/daily-stats" not in paths
    assert f"{settings.API_V1_STR}/cron/llm-call-retention" not in paths


def test_cron_intervals_match_to_prevent_sentry_monitor_drift() -> None:
    """
    The external cron script (scripts/python/invoke-cron.py) drives both
    /cron/evaluations and /cron/pending-jobs from a single CRON_INTERVAL_MINUTES.
    Both Sentry monitors must therefore expect the same cadence, otherwise the
    pending-jobs monitor will report missed/timeout check-ins even when the
    script is healthy.
    """
    assert (
        settings.CRON_INTERVAL_MINUTES == settings.PENDING_JOB_MONITOR_INTERVAL_MINUTES
    ), (
        "CRON_INTERVAL_MINUTES and PENDING_JOB_MONITOR_INTERVAL_MINUTES must "
        "stay in sync; the cron script uses a single interval to invoke both "
        "endpoints. Update invoke-cron.py to use independent intervals before "
        "diverging these settings."
    )
