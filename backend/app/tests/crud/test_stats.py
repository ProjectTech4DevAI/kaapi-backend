from unittest.mock import MagicMock

import pytest
from sqlalchemy import delete
from sqlmodel import Session

from app.crud.stats import (
    WEBHOOK_FAILING_ENDPOINTS,
    WEBHOOK_FAILURES,
    WEBHOOK_RETRY_RATE_BY_ENDPOINT,
    WEBHOOK_SUMMARY,
    _rows,
    _simple_count_sql,
    get_daily_stats,
)
from app.models.webhook_log import WebhookDeliveryStatusEnum, WebhookLog
from app.tests.utils.auth import TestAuthContext
from app.tests.utils.utils import random_lower_string
from app.tests.utils.webhook_log import create_webhook_log

EXPECTED_SECTIONS = {
    "LLM Calls",
    "LLM Tokens",
    "LLM Modality",
    "Jobs by Type",
    "Webhook Summary",
    "Webhook Failures",
    "Failing Endpoints",
    "Webhook Retry Rate by Endpoint",
    "Evaluation Runs",
    "STT Results",
    "TTS Results",
    "Assessments",
}


def test_get_daily_stats_runs_every_section_and_maps_rows():
    row = {"organization": "Acme", "project": "Alpha", "calls_7d": 5}
    session = MagicMock()
    execute = session.connection.return_value.execute
    execute.return_value.mappings.return_value.all.return_value = [row]

    stats = get_daily_stats(session=session)

    assert set(stats) == EXPECTED_SECTIONS
    assert execute.call_count == len(EXPECTED_SECTIONS)  # one query per section
    assert stats["LLM Calls"] == [row]  # _rows unpacks each mapping into a dict


def test_simple_count_sql_rejects_unsafe_table_identifiers():
    """SIMPLE_COUNT_TABLES is hardcoded today, so this never fires in practice —
    but it's the only thing standing between a future caller and raw SQL
    injection via string formatting, so it must actually raise."""
    with pytest.raises(ValueError, match="unsafe table identifier"):
        _simple_count_sql("evaluation_run; DROP TABLE webhook_log;--")


def _isolate_webhook_log(db: Session) -> None:
    """The webhook SQL aggregates the whole table, so seed rows must be the only ones.
    Safe: the db fixture rolls this delete back."""
    db.exec(delete(WebhookLog))


class TestWebhookSummary:
    def test_rejected_rows_excluded_from_every_rate(
        self, db: Session, user_api_key: TestAuthContext
    ) -> None:
        _isolate_webhook_log(db)
        create_webhook_log(db, attempt_count=1, latency=100.0)
        create_webhook_log(db, attempt_count=3, latency=5000.0)
        failing_url = f"https://bad.example.com/{random_lower_string()}"
        for _ in range(6):
            create_webhook_log(
                db,
                status=WebhookDeliveryStatusEnum.FAILED,
                url=failing_url,
                attempt_count=4,
                status_code=500,
                latency=900.0,
            )
        create_webhook_log(
            db,
            status=WebhookDeliveryStatusEnum.REJECTED,
            attempt_count=0,
            latency=None,
            status_code=None,
        )

        [summary] = _rows(db, WEBHOOK_SUMMARY)

        assert summary["sent"] == 8
        assert summary["rejected"] == 1
        assert summary["failed"] == 6
        assert summary["first_attempt_success_pct"] == 12.5
        assert summary["eventual_success_pct"] == 25.0
        assert summary["retry_rate"] == 2.5

    def test_latency_figures_use_first_attempt_deliveries_only(
        self, db: Session
    ) -> None:
        _isolate_webhook_log(db)
        create_webhook_log(db, attempt_count=1, latency=100.0)
        create_webhook_log(db, attempt_count=3, latency=9000.0)  # backoff-inflated
        create_webhook_log(
            db,
            status=WebhookDeliveryStatusEnum.FAILED,
            attempt_count=4,
            latency=20000.0,
            status_code=500,
        )

        [summary] = _rows(db, WEBHOOK_SUMMARY)

        assert summary["p95_latency_ms"] == 100.0
        assert summary["slow_over_3s"] == 0

    def test_empty_window_yields_null_rates_not_division_error(
        self, db: Session
    ) -> None:
        _isolate_webhook_log(db)

        [summary] = _rows(db, WEBHOOK_SUMMARY)

        assert summary["sent"] == 0
        assert summary["first_attempt_success_pct"] is None
        assert summary["eventual_success_pct"] is None
        assert summary["retry_rate"] is None


class TestFailingEndpoints:
    def test_six_failures_listed_five_below_threshold(self, db: Session) -> None:
        _isolate_webhook_log(db)
        listed = f"https://listed.example.com/{random_lower_string()}"
        below = f"https://below.example.com/{random_lower_string()}"
        for _ in range(6):
            create_webhook_log(
                db,
                status=WebhookDeliveryStatusEnum.FAILED,
                url=listed,
                attempt_count=4,
                status_code=503,
            )
        for _ in range(5):
            create_webhook_log(
                db,
                status=WebhookDeliveryStatusEnum.FAILED,
                url=below,
                attempt_count=4,
                status_code=500,
            )

        rows = _rows(db, WEBHOOK_FAILING_ENDPOINTS)

        assert len(rows) == 1
        assert rows[0]["endpoint"].startswith("listed.example.com/")
        assert rows[0]["failures_24h"] == 6
        assert rows[0]["last_status_code"] == 503
        assert rows[0]["failing_since"] is not None

    def test_endpoint_strips_query_and_fragment(self, db: Session) -> None:
        _isolate_webhook_log(db)
        base = f"https://hooks.example.com/{random_lower_string()}"
        for _ in range(6):
            create_webhook_log(
                db,
                status=WebhookDeliveryStatusEnum.FAILED,
                url=f"{base}?token=secret#frag",
                attempt_count=4,
                status_code=500,
            )

        [row] = _rows(db, WEBHOOK_FAILING_ENDPOINTS)

        assert row["endpoint"].startswith("hooks.example.com/")
        assert "token=secret" not in row["endpoint"]
        assert row["failures_24h"] == 6  # grouped despite the token in the raw url

    def test_endpoint_never_exposes_credentials_or_path_tokens(
        self, db: Session
    ) -> None:
        """Regression test: a webhook URL's userinfo or path-embedded token (the norm
        for real providers like Discord/Slack) must never reach the Discord digest."""
        _isolate_webhook_log(db)
        path_token = f"hook/{random_lower_string()}"
        url = f"https://user:supersecret@hooks.example.com/{path_token}"
        for _ in range(6):
            create_webhook_log(
                db,
                status=WebhookDeliveryStatusEnum.FAILED,
                url=url,
                attempt_count=4,
                status_code=500,
            )

        [row] = _rows(db, WEBHOOK_FAILING_ENDPOINTS)

        assert row["endpoint"].startswith("hooks.example.com/")
        assert "supersecret" not in row["endpoint"]
        assert path_token not in row["endpoint"]

    def test_endpoint_strips_password_containing_at_sign(self, db: Session) -> None:
        _isolate_webhook_log(db)
        url = f"https://user:p@ss@hooks.example.com/{random_lower_string()}"
        for _ in range(6):
            create_webhook_log(
                db,
                status=WebhookDeliveryStatusEnum.FAILED,
                url=url,
                attempt_count=4,
                status_code=500,
            )

        [row] = _rows(db, WEBHOOK_FAILING_ENDPOINTS)

        assert row["endpoint"].startswith("hooks.example.com/")
        assert "ss@" not in row["endpoint"]

    def test_endpoints_differing_only_by_credentials_group_together(
        self, db: Session
    ) -> None:
        _isolate_webhook_log(db)
        path = f"hook/{random_lower_string()}"
        for _ in range(3):
            create_webhook_log(
                db,
                status=WebhookDeliveryStatusEnum.FAILED,
                url=f"https://user:pass1@hooks.example.com/{path}",
                attempt_count=4,
                status_code=500,
            )
        for _ in range(3):
            create_webhook_log(
                db,
                status=WebhookDeliveryStatusEnum.FAILED,
                url=f"https://hooks.example.com/{path}",
                attempt_count=4,
                status_code=500,
            )

        [row] = _rows(db, WEBHOOK_FAILING_ENDPOINTS)

        assert row["failures_24h"] == 6

    def test_delivered_rows_never_listed(self, db: Session) -> None:
        _isolate_webhook_log(db)
        url = f"https://hooks.example.com/{random_lower_string()}"
        for _ in range(10):
            create_webhook_log(db, url=url)

        assert _rows(db, WEBHOOK_FAILING_ENDPOINTS) == []


class TestRetryRateByEndpoint:
    def test_rejected_rows_excluded_from_endpoint_retry_rate(self, db: Session) -> None:
        _isolate_webhook_log(db)
        url = f"https://hooks.example.com/{random_lower_string()}"
        for _ in range(5):
            create_webhook_log(db, url=url, attempt_count=1)
        for _ in range(5):
            create_webhook_log(db, url=url, attempt_count=3)
        for _ in range(4):
            create_webhook_log(
                db,
                status=WebhookDeliveryStatusEnum.REJECTED,
                url=url,
                attempt_count=0,
                latency=None,
                status_code=None,
            )

        [row] = _rows(db, WEBHOOK_RETRY_RATE_BY_ENDPOINT)

        assert row["endpoint"].startswith("hooks.example.com/")
        assert row["sent_24h"] == 10  # the 4 REJECTED rows are not counted
        assert row["retry_rate"] == 1.0

    def test_endpoint_below_ten_sends_omitted(self, db: Session) -> None:
        _isolate_webhook_log(db)
        url = f"https://hooks.example.com/{random_lower_string()}"
        for _ in range(9):
            create_webhook_log(db, url=url, attempt_count=2)

        assert _rows(db, WEBHOOK_RETRY_RATE_BY_ENDPOINT) == []


class TestWebhookFailuresByTenant:
    def test_failures_attributed_to_org_and_project(
        self, db: Session, user_api_key: TestAuthContext
    ) -> None:
        _isolate_webhook_log(db)
        create_webhook_log(
            db,
            status=WebhookDeliveryStatusEnum.FAILED,
            attempt_count=4,
            status_code=500,
            organization_id=user_api_key.organization_id,
            project_id=user_api_key.project_id,
        )
        create_webhook_log(db)  # delivered: must not create a row

        rows = get_daily_stats(session=db)["Webhook Failures"]

        assert len(rows) == 1
        assert rows[0]["failed_24h"] == 1
        assert rows[0]["project"] is not None

    def test_unattributed_failures_still_reported(self, db: Session) -> None:
        _isolate_webhook_log(db)
        create_webhook_log(
            db,
            status=WebhookDeliveryStatusEnum.FAILED,
            attempt_count=4,
            status_code=500,
            organization_id=None,
            project_id=None,
        )

        [row] = _rows(db, WEBHOOK_FAILURES)

        assert row["organization"] is None  # LEFT JOIN keeps the untagged row
        assert row["failed_24h"] == 1
