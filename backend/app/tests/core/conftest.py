import logging
from collections.abc import Iterator

import pytest
import sentry_sdk
from sentry_sdk.integrations.dedupe import DedupeIntegration
from sentry_sdk.integrations.logging import LoggingIntegration
from sentry_sdk.types import Event, Hint

from app.core import middleware


@pytest.fixture
def sentry_events() -> Iterator[list[Event]]:
    """Real Sentry client whose before_send records events instead of sending them."""
    events: list[Event] = []

    def _record(event: Event, _hint: Hint) -> None:
        events.append(event)
        return None

    sentry_sdk.init(
        dsn="https://public@sentry.invalid/1",
        before_send=_record,
        default_integrations=False,
        auto_enabling_integrations=False,
        integrations=[
            LoggingIntegration(event_level=logging.ERROR),
            DedupeIntegration(),
        ],
    )
    yield events
    sentry_sdk.get_global_scope().set_client(None)


@pytest.fixture(autouse=True)
def reset_client_error_throttle() -> Iterator[None]:
    """Clear the per-worker 4xx Sentry throttle so one test's events cannot suppress another's."""
    middleware._client_error_last_reported.clear()
    yield
    middleware._client_error_last_reported.clear()
