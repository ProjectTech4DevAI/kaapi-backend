"""Sentry metrics emitter plus platform monitors: stale pending jobs, rate-threshold alerts."""

import logging
from collections.abc import Mapping
from typing import Literal
from urllib.parse import urlparse

import sentry_sdk

from app.core.telemetry.constants import (
    ALERT_TYPE,
    CALLBACK_RESPONSE_STATUS_CODE,
    SERVER_ADDRESS,
    TENANT_ORG_ID,
    TENANT_PROJECT_ID,
    WEBHOOK_FIRST_ATTEMPT,
    WEBHOOK_RESOURCE_TYPE,
    WEBHOOK_STATUS,
)

logger = logging.getLogger(__name__)

MetricType = Literal["count", "gauge", "distribution"]
MetricAttributes = Mapping[str, str | int | float]


def emit_sentry_metric(
    metric_type: MetricType,
    name: str,
    value: float,
    *,
    unit: str | None = None,
    attributes: MetricAttributes | None = None,
) -> None:
    """Best-effort Sentry metric emission. No-op if SDK is not active."""
    try:
        if not sentry_sdk.get_client().is_active():
            return
        emitter = getattr(sentry_sdk.metrics, metric_type)
        emitter(name=name, value=value, unit=unit, attributes=dict(attributes or {}))
    except Exception:
        logger.debug("[emit_sentry_metric] Failed to emit %s (%s)", name, metric_type)


def _webhook_delivery_attrs(
    *,
    status: str,
    first_attempt: bool,
    resource_type: str | None,
    url: str,
    status_code: int | None,
    organization_id: int | None,
    project_id: int | None,
) -> dict[str, str]:
    attrs: dict[str, str] = {
        WEBHOOK_STATUS: status,
        WEBHOOK_FIRST_ATTEMPT: "true" if first_attempt else "false",
    }
    if resource_type is not None:
        attrs[WEBHOOK_RESOURCE_TYPE] = resource_type

    # Host only: the full URL can carry client tokens in its query string.
    try:
        hostname = urlparse(url).hostname
    except ValueError:
        hostname = None
    if hostname:
        attrs[SERVER_ADDRESS] = hostname

    if status_code is not None:
        attrs[CALLBACK_RESPONSE_STATUS_CODE] = str(status_code)
    if organization_id is not None:
        attrs[TENANT_ORG_ID] = str(organization_id)
    if project_id is not None:
        attrs[TENANT_PROJECT_ID] = str(project_id)
    return attrs


def record_webhook_delivery(
    *,
    status: str,
    first_attempt: bool,
    resource_type: str | None,
    url: str,
    status_code: int | None,
    organization_id: int | None,
    project_id: int | None,
    duration_ms: float | None = None,
    retries: int | None = None,
) -> None:
    """`duration_ms` and `retries` stay None for REJECTED deliveries, which never
    reached the network."""
    attrs = _webhook_delivery_attrs(
        status=status,
        first_attempt=first_attempt,
        resource_type=resource_type,
        url=url,
        status_code=status_code,
        organization_id=organization_id,
        project_id=project_id,
    )

    emit_sentry_metric("count", "webhook.delivery.count", 1, attributes=attrs)
    if duration_ms is not None:
        emit_sentry_metric(
            "distribution",
            "webhook.delivery.duration",
            duration_ms,
            unit="millisecond",
            attributes=attrs,
        )
    if retries is not None:
        emit_sentry_metric(
            "count", "webhook.delivery.retries", retries, attributes=attrs
        )


def record_stale_pending_jobs(
    *,
    table: str,
    status: str,
    stale_count: int,
    oldest_age_seconds: int | None,
    job_type: str | None = None,
    action_type: str | None = None,
    dimensional: bool = False,
) -> None:
    """Emit aggregate pending-job monitor metrics to Sentry.

    When ``dimensional`` is True, the metric is emitted under a separate
    name so per-group counts (grouped by job_type/action_type) do not get
    summed together with the table-level count in Sentry dashboards.
    """
    attrs: dict[str, str] = {
        "job.table": table,
        "job.status": status,
    }
    if job_type:
        attrs["job.type"] = job_type
    if action_type:
        attrs["job.action_type"] = action_type

    count_metric = (
        "jobs.pending.stale.by_dimension.count"
        if dimensional
        else "jobs.pending.stale.count"
    )
    age_metric = (
        "jobs.pending.oldest_age_seconds.by_dimension"
        if dimensional
        else "jobs.pending.oldest_age_seconds"
    )

    emit_sentry_metric(
        "gauge",
        count_metric,
        stale_count,
        attributes=attrs,
    )
    if oldest_age_seconds is not None:
        emit_sentry_metric(
            "gauge",
            age_metric,
            oldest_age_seconds,
            unit="second",
            attributes=attrs,
        )


def record_rate_threshold(
    *,
    project_id: int,
    project_name: str | None,
    category: str,
    request_count: int,
    threshold: int,
) -> None:
    """Emit rate threshold exceeded event to Sentry."""

    try:
        if not sentry_sdk.get_client().is_active():
            return
        with sentry_sdk.new_scope() as scope:
            scope.set_tag(ALERT_TYPE, "threshold_rate_monitor")
            scope.set_tag(TENANT_PROJECT_ID, str(project_id))
            scope.set_tag("http.route_category", category)
            scope.set_extra("request_count", request_count)
            scope.set_extra("threshold", threshold)
            sentry_sdk.capture_message(
                f"[Threshold-Monitor] {category} rate limit exceeded for project {project_id} | {project_name}: {request_count} req/min "
                f"(limit {threshold}/min)",
                level="warning",
            )
    except Exception:
        logger.exception("[record_rate_threshold] Failed to emit alert")


def record_rate_limit_exceeded(
    *,
    organization_id: int,
    project_id: int | None,
    category: str,
    limit_per_minute: int,
) -> None:
    """Emit a Sentry warning when an organization's request is rejected by the rate limiter."""

    try:
        if not sentry_sdk.get_client().is_active():
            return
        with sentry_sdk.new_scope() as scope:
            scope.set_tag(ALERT_TYPE, "rate_limit_exceeded")
            scope.set_tag(TENANT_ORG_ID, str(organization_id))
            if project_id is not None:
                scope.set_tag(TENANT_PROJECT_ID, str(project_id))
            scope.set_tag("http.route_category", category)
            scope.set_extra("limit_per_minute", limit_per_minute)
            sentry_sdk.capture_message(
                f"[Rate-Limit] {category} request rejected for organization "
                f"{organization_id} (limit {limit_per_minute}/min)",
                level="warning",
            )
    except Exception:
        logger.exception("[record_rate_limit_exceeded] Failed to emit alert")
