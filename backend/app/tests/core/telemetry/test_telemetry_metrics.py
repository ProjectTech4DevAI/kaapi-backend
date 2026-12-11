from unittest.mock import MagicMock, patch

from app.core.telemetry import metrics


def _active_sentry() -> MagicMock:
    fake = MagicMock()
    fake.get_client.return_value.is_active.return_value = True
    return fake


def _record_webhook(fake: MagicMock, **overrides) -> None:
    kwargs = {
        "status": "DELIVERED",
        "first_attempt": True,
        "resource_type": "LLM_CALL",
        "url": "https://example.com/webhook",
        "status_code": 200,
        "organization_id": 7,
        "project_id": 9,
    }
    kwargs.update(overrides)
    with patch.object(metrics, "sentry_sdk", fake):
        metrics.record_webhook_delivery(**kwargs)


def _counts(fake: MagicMock) -> dict[str, dict]:
    return {c.kwargs["name"]: c.kwargs for c in fake.metrics.count.call_args_list}


class TestRecordWebhookDelivery:
    def test_delivered_emits_count_duration_and_retries(self) -> None:
        fake = _active_sentry()
        _record_webhook(fake, duration_ms=123.5, retries=2, first_attempt=False)

        counts = _counts(fake)
        assert counts["webhook.delivery.count"]["value"] == 1
        assert counts["webhook.delivery.retries"]["value"] == 2
        [dist] = fake.metrics.distribution.call_args_list
        assert dist.kwargs["name"] == "webhook.delivery.duration"
        assert dist.kwargs["value"] == 123.5
        assert dist.kwargs["unit"] == "millisecond"

    def test_rejected_emits_count_only(self) -> None:
        fake = _active_sentry()
        _record_webhook(fake, status="REJECTED", status_code=None)

        assert list(_counts(fake)) == ["webhook.delivery.count"]
        fake.metrics.distribution.assert_not_called()

    def test_zero_retries_still_emitted(self) -> None:
        fake = _active_sentry()
        _record_webhook(fake, duration_ms=10.0, retries=0)

        assert _counts(fake)["webhook.delivery.retries"]["value"] == 0

    def test_first_attempt_serialized_as_string(self) -> None:
        fake = _active_sentry()
        _record_webhook(fake, first_attempt=True)
        true_attrs = _counts(fake)["webhook.delivery.count"]["attributes"]

        fake = _active_sentry()
        _record_webhook(fake, first_attempt=False)
        false_attrs = _counts(fake)["webhook.delivery.count"]["attributes"]

        assert true_attrs["webhook.first_attempt"] == "true"
        assert false_attrs["webhook.first_attempt"] == "false"

    def test_attributes_are_tenant_tagged_strings(self) -> None:
        fake = _active_sentry()
        _record_webhook(fake, status="FAILED", status_code=503)

        attrs = _counts(fake)["webhook.delivery.count"]["attributes"]
        assert attrs["webhook.status"] == "FAILED"
        assert attrs["webhook.resource_type"] == "LLM_CALL"
        assert attrs["callback.response.status_code"] == "503"
        assert attrs["tenant.org_id"] == "7"
        assert attrs["tenant.project_id"] == "9"

    def test_none_valued_optionals_are_omitted(self) -> None:
        fake = _active_sentry()
        _record_webhook(
            fake,
            resource_type=None,
            status_code=None,
            organization_id=None,
            project_id=None,
        )

        attrs = _counts(fake)["webhook.delivery.count"]["attributes"]
        assert set(attrs) == {
            "webhook.status",
            "webhook.first_attempt",
            "server.address",
        }

    def test_server_address_is_host_only(self) -> None:
        fake = _active_sentry()
        _record_webhook(fake, url="https://example.com/webhook?token=secret")

        attrs = _counts(fake)["webhook.delivery.count"]["attributes"]
        assert attrs["server.address"] == "example.com"
        assert not any("secret" in str(v) for v in attrs.values())

    def test_unparseable_url_omits_server_address(self) -> None:
        fake = _active_sentry()
        _record_webhook(fake, url="not a url")

        assert (
            "server.address"
            not in _counts(fake)["webhook.delivery.count"]["attributes"]
        )

    def test_malformed_ipv6_url_raises_value_error_and_omits_server_address(
        self,
    ) -> None:
        """urlparse(...).hostname raises ValueError (not just None) for an
        unterminated IPv6 bracket; that's a distinct failure mode from a plain
        unparseable string and must be caught, not propagated."""
        fake = _active_sentry()
        _record_webhook(fake, url="https://[::1")

        assert (
            "server.address"
            not in _counts(fake)["webhook.delivery.count"]["attributes"]
        )


class TestRecordStalePendingJobs:
    def test_table_level_metrics(self) -> None:
        fake = _active_sentry()
        with patch.object(metrics, "sentry_sdk", fake):
            metrics.record_stale_pending_jobs(
                table="batch_job",
                status="pending",
                stale_count=3,
                oldest_age_seconds=90,
            )
        names = {c.kwargs["name"]: c.kwargs for c in fake.metrics.gauge.call_args_list}
        assert names["jobs.pending.stale.count"]["value"] == 3
        assert names["jobs.pending.oldest_age_seconds"]["unit"] == "second"
        assert (
            names["jobs.pending.stale.count"]["attributes"]["job.table"] == "batch_job"
        )

    def test_dimensional_metrics_without_age(self) -> None:
        fake = _active_sentry()
        with patch.object(metrics, "sentry_sdk", fake):
            metrics.record_stale_pending_jobs(
                table="job",
                status="pending",
                stale_count=1,
                oldest_age_seconds=None,
                job_type="llm",
                action_type="call",
                dimensional=True,
            )
        names = {c.kwargs["name"]: c.kwargs for c in fake.metrics.gauge.call_args_list}
        assert list(names) == ["jobs.pending.stale.by_dimension.count"]
        attrs = names["jobs.pending.stale.by_dimension.count"]["attributes"]
        assert attrs["job.type"] == "llm"
        assert attrs["job.action_type"] == "call"
