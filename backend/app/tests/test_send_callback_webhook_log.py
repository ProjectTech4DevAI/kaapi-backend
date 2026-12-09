from unittest.mock import MagicMock, patch

import pytest
import requests
from sqlmodel import Session, select

from app.models.webhook_log import (
    WebhookDeliveryStatusEnum,
    WebhookLog,
    WebhookResourceTypeEnum,
)
from app.tests.utils.auth import TestAuthContext
from app.tests.utils.utils import random_lower_string
from app.utils import send_callback


class _NonClosingSession:
    def __init__(self, session: Session):
        self._session = session

    def __enter__(self) -> Session:
        return self._session

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


@pytest.fixture(autouse=True)
def no_webhook_log() -> None:
    """Override conftest's no-op so the real webhook_log write runs here."""


@pytest.fixture
def callback_url(db: Session, no_retry_backoff: None):
    # _save_webhook_log opens its own Session(engine); route it into the
    # transactional db fixture so rows are visible here and rolled back after.
    with (
        patch("app.utils.Session", side_effect=lambda _e: _NonClosingSession(db)),
        patch("app.utils.validate_callback_url"),
    ):
        yield f"https://hooks.example.com/{random_lower_string()}"


def _response(status_code: int, text: str) -> MagicMock:
    return MagicMock(status_code=status_code, text=text)


def _http_error(status_code: int, text: str) -> requests.HTTPError:
    return requests.HTTPError(
        f"{status_code} Server Error", response=_response(status_code, text)
    )


def _logs(db: Session, url: str) -> list[WebhookLog]:
    return list(db.exec(select(WebhookLog).where(WebhookLog.url == url)).all())


def test_rejected_url_records_rejected_row(db: Session, callback_url: str) -> None:
    with (
        patch("app.utils.validate_callback_url", side_effect=ValueError("private IP")),
        patch("app.utils._post_callback") as post,
    ):
        assert send_callback(callback_url, {"x": 1}) is False

    post.assert_not_called()  # SSRF guard: no request may leave
    [log] = _logs(db, callback_url)
    assert log.status == WebhookDeliveryStatusEnum.REJECTED
    assert log.attempt_count == 0
    assert log.status_code is None
    assert log.latency is None
    assert log.error == "private IP"


def test_delivered_first_try(db: Session, callback_url: str) -> None:
    with patch("app.utils._post_callback", return_value=_response(200, "ok")):
        assert send_callback(callback_url, {"x": 1}) is True

    [log] = _logs(db, callback_url)
    assert log.status == WebhookDeliveryStatusEnum.DELIVERED
    assert log.attempt_count == 1
    assert log.status_code == 200
    assert log.latency is not None and log.latency >= 0
    assert log.response_body == "ok"
    assert log.error is None


def test_delivered_after_retries_counts_attempts(
    db: Session, callback_url: str
) -> None:
    outcomes = [
        _http_error(503, "busy"),
        requests.ConnectionError("reset"),
        _response(200, "ok"),
    ]
    with patch("app.utils._post_callback", side_effect=outcomes):
        assert send_callback(callback_url, {"x": 1}) is True

    [log] = _logs(db, callback_url)
    assert log.status == WebhookDeliveryStatusEnum.DELIVERED
    assert log.attempt_count == 3
    assert log.status_code == 200


def test_exhausted_http_error_records_failed_with_truncated_body(
    db: Session, callback_url: str
) -> None:
    with patch(
        "app.utils._post_callback", side_effect=_http_error(500, "e" * 2500)
    ) as post:
        assert send_callback(callback_url, {"x": 1}) is False

    assert post.call_count == 4
    [log] = _logs(db, callback_url)
    assert log.status == WebhookDeliveryStatusEnum.FAILED
    assert log.attempt_count == 4
    assert log.status_code == 500
    assert log.response_body == "e" * 2000
    assert log.error == "500 Server Error"


def test_exhausted_connection_error_has_no_status_code(
    db: Session, callback_url: str
) -> None:
    with patch(
        "app.utils._post_callback", side_effect=requests.ConnectionError("refused")
    ):
        assert send_callback(callback_url, {"x": 1}) is False

    [log] = _logs(db, callback_url)
    assert log.status == WebhookDeliveryStatusEnum.FAILED
    assert log.attempt_count == 4
    assert log.status_code is None
    assert log.latency is not None and log.latency >= 0
    assert log.response_body is None
    assert "refused" in log.error


@pytest.mark.parametrize("secret, signed", [("s3cret", True), (None, False)])
def test_attribution_and_request_metadata_stored(
    db: Session,
    callback_url: str,
    user_api_key: TestAuthContext,
    secret: str | None,
    signed: bool,
) -> None:
    payload = {"success": True, "data": {"answer": "hi"}}
    with patch("app.utils._post_callback", return_value=_response(200, "")):
        send_callback(
            callback_url,
            payload,
            secret,
            resource_type=WebhookResourceTypeEnum.LLM_CALL,
            resource_id="job-123",
            project_id=user_api_key.project_id,
            organization_id=user_api_key.organization_id,
            request_metadata={"conversation_id": "c-1"},
        )

    [log] = _logs(db, callback_url)
    assert log.signed is signed
    assert log.resource_type == WebhookResourceTypeEnum.LLM_CALL
    assert log.resource_id == "job-123"
    assert log.project_id == user_api_key.project_id
    assert log.organization_id == user_api_key.organization_id
    assert log.request_metadata == {"conversation_id": "c-1"}
    # compact JSON: {"success":true,"data":{"answer":"hi"}}
    assert log.request_bytes == 39


def test_request_metadata_null_when_omitted(db: Session, callback_url: str) -> None:
    with patch("app.utils._post_callback", return_value=_response(200, "ok")):
        send_callback(callback_url, {"request_metadata": {"leak": True}})

    [log] = _logs(db, callback_url)
    # payload's own request_metadata key must not be picked up; only the kwarg counts
    assert log.request_metadata is None


def test_payload_is_not_persisted() -> None:
    assert "request_body" not in WebhookLog.__table__.columns
    assert not hasattr(WebhookLog, "request_body")


class TestDeliveryMetrics:
    def test_rejected_url_reports_no_network_figures(
        self, db: Session, callback_url: str
    ) -> None:
        with (
            patch(
                "app.utils.validate_callback_url", side_effect=ValueError("private IP")
            ),
            patch("app.utils.record_webhook_delivery") as record,
        ):
            send_callback(callback_url, {"x": 1})

        kwargs = record.call_args.kwargs
        assert kwargs["status"] == "REJECTED"
        assert kwargs["first_attempt"] is True
        # never reached the network, so latency and retries are meaningless
        assert kwargs.get("duration_ms") is None
        assert kwargs.get("retries") is None

    def test_delivered_first_try_reports_zero_retries(
        self, db: Session, callback_url: str, user_api_key: TestAuthContext
    ) -> None:
        with (
            patch("app.utils._post_callback", return_value=_response(200, "ok")),
            patch("app.utils.record_webhook_delivery") as record,
        ):
            send_callback(
                callback_url,
                {"x": 1},
                resource_type=WebhookResourceTypeEnum.LLM_CALL,
                organization_id=user_api_key.organization_id,
                project_id=user_api_key.project_id,
            )

        record.assert_called_once()
        kwargs = record.call_args.kwargs
        assert kwargs["status"] == "DELIVERED"
        assert kwargs["first_attempt"] is True
        assert kwargs["retries"] == 0
        assert kwargs["status_code"] == 200
        assert kwargs["duration_ms"] > 0
        assert kwargs["resource_type"] == "LLM_CALL"  # enum serialized for the metric
        assert kwargs["organization_id"] == user_api_key.organization_id

    def test_delivered_after_retries_is_not_first_attempt(
        self, db: Session, callback_url: str
    ) -> None:
        outcomes = [_http_error(503, "busy"), _response(200, "ok")]
        with (
            patch("app.utils._post_callback", side_effect=outcomes),
            patch("app.utils.record_webhook_delivery") as record,
        ):
            send_callback(callback_url, {"x": 1})

        kwargs = record.call_args.kwargs
        assert kwargs["first_attempt"] is False
        assert kwargs["retries"] == 1

    def test_exhausted_retries_report_failed(
        self, db: Session, callback_url: str
    ) -> None:
        with (
            patch("app.utils._post_callback", side_effect=_http_error(500, "boom")),
            patch("app.utils.record_webhook_delivery") as record,
        ):
            send_callback(callback_url, {"x": 1})

        record.assert_called_once()
        kwargs = record.call_args.kwargs
        assert kwargs["status"] == "FAILED"
        assert kwargs["first_attempt"] is False
        assert kwargs["retries"] == 3  # CALLBACK_MAX_ATTEMPTS of 4, minus the first try
        assert kwargs["status_code"] == 500
        assert kwargs["duration_ms"] > 0


def test_log_write_failure_does_not_change_outcome(
    db: Session, callback_url: str
) -> None:
    with (
        patch("app.utils._post_callback", return_value=_response(200, "ok")),
        patch(
            "app.crud.webhook_log.create_webhook_log",
            side_effect=RuntimeError("db down"),
        ),
    ):
        assert send_callback(callback_url, {"x": 1}) is True

    assert _logs(db, callback_url) == []
