from sqlmodel import Session

from app.models.webhook_log import (
    WebhookDeliveryStatusEnum,
    WebhookLog,
    WebhookResourceTypeEnum,
)
from app.tests.utils.utils import random_lower_string


def create_webhook_log(
    db: Session,
    *,
    status: WebhookDeliveryStatusEnum = WebhookDeliveryStatusEnum.DELIVERED,
    url: str | None = None,
    attempt_count: int = 1,
    latency: float | None = 100.0,
    status_code: int | None = 200,
    resource_type: WebhookResourceTypeEnum | None = None,
    organization_id: int | None = None,
    project_id: int | None = None,
    error: str | None = None,
) -> WebhookLog:
    log = WebhookLog(
        url=url or f"https://hooks.example.com/{random_lower_string()}",
        status=status,
        status_code=status_code,
        attempt_count=attempt_count,
        latency=latency,
        resource_type=resource_type,
        organization_id=organization_id,
        project_id=project_id,
        error=error,
        request_bytes=42,
        signed=False,
    )
    db.add(log)
    db.flush()
    return log
