import json
import logging
import time
from collections.abc import AsyncIterator

import sentry_sdk
from asgi_correlation_id import correlation_id
from fastapi import Request, Response
from opentelemetry import trace
from starlette.middleware.base import RequestResponseEndpoint
from starlette.status import (
    HTTP_429_TOO_MANY_REQUESTS,
    HTTP_500_INTERNAL_SERVER_ERROR,
)
from starlette.types import ASGIApp, Receive, Scope, Send

from app.core.telemetry.constants import (
    HTTP_REQUEST_BODY_SIZE,
    CORRELATION_ID,
    ERROR_REPORTED_STATE,
    HTTP_METHOD,
    HTTP_ROUTE,
    HTTP_STATUS_CODE,
    RESPONSE_CONTEXT,
)
from app.core.config import settings
from app.core.logger import log_service_name
from app.core.telemetry import record_http_request, record_unmatched_request
from app.core.telemetry.http import HTTP_ERROR_STATUS_THRESHOLD, UNMATCHED_ROUTE

logger = logging.getLogger("http_request_logger")

RESPONSE_ERROR_MAX_CHARS: int = 1000

HTTP_ERROR_FINGERPRINT_PREFIX: str = "http-error"

_client_error_last_reported: dict[tuple[str, str, int], float] = {}

SILENT_LOG_PATHS: frozenset[str] = frozenset(
    {
        "/health",
        f"{settings.API_V1_STR}/utils/health",
    }
)

CRON_PATH_PREFIX: str = f"{settings.API_V1_STR}/cron/"

TRACE_EXCLUDED_PATH_PREFIXES: frozenset[str] = frozenset({CRON_PATH_PREFIX})


class StripTrailingSlashMiddleware:
    """
    Rewrite '/foo/' to '/foo' before routing so both forms hit the same handler.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            path = scope["path"]
            if len(path) > 1 and path.endswith("/"):
                scope = dict(scope)
                scope["path"] = path[:-1]
                raw_path = scope.get("raw_path")
                if raw_path is not None and raw_path.endswith(b"/"):
                    scope["raw_path"] = raw_path[:-1]
        await self.app(scope, receive, send)


def _resolve_http_route(request: Request) -> str:
    """
    Resolve the HTTP route for telemetry and logging.
    Uses the route's path template if available, otherwise falls back to the raw path.
    """
    route = request.scope.get("route")
    templated = getattr(route, "path", None)
    return templated or UNMATCHED_ROUTE


async def http_request_logger(
    request: Request, call_next: RequestResponseEndpoint
) -> Response:
    if request.url.path.startswith(CRON_PATH_PREFIX):
        with log_service_name(settings.CRON_SERVICE_NAME):
            return await _log_http_request(request, call_next)

    return await _log_http_request(request, call_next)


def _resolve_request_body_size(request: Request) -> int:
    """
    Read the request payload size from Content-Length.
    Returns 0 when the header is absent or malformed (e.g. chunked transfer).
    """
    try:
        return int(request.headers.get("content-length") or 0)
    except ValueError:
        return 0


async def _replay_body(body: bytes) -> AsyncIterator[bytes]:
    yield body


async def _read_response_error(response: Response) -> str:
    """Read the error message sent to the client, then re-arm the body so it is still streamed.

    Takes the `error` field of an APIResponse body, else the raw text, capped in length.
    """
    body = b"".join([chunk async for chunk in response.body_iterator])
    response.body_iterator = _replay_body(body)
    text = body.decode(errors="replace")
    try:
        payload = json.loads(text)
    except ValueError:
        payload = None
    if isinstance(payload, dict) and payload.get("error") is not None:
        text = str(payload["error"])
    return text[:RESPONSE_ERROR_MAX_CHARS]


def _claim_client_error_report(key: tuple[str, str, int]) -> bool:
    """Allow one Sentry event per method + route + status per throttle window in this worker.

    Bounded by the number of routed method/route/status combinations; unmatched routes never reach it.
    """
    now = time.monotonic()
    last_reported = _client_error_last_reported.get(key)
    if (
        last_reported is not None
        and now - last_reported < settings.SENTRY_4XX_THROTTLE_SECONDS_PER_WORKER
    ):
        return False
    _client_error_last_reported[key] = now
    return True


def _log_request_outcome(
    request: Request,
    *,
    http_route: str,
    status: int,
    message: str,
    response_error: str | None,
) -> None:
    """Log the request by status; send a Sentry warning for 4xx, an error for 5xx.

    4xx skips 429 and is throttled per worker; a 5xx a handler already reported is only logged.
    Fingerprint is method + route template + status so path IDs do not split one failure into many issues.
    """
    if status < HTTP_ERROR_STATUS_THRESHOLD:
        logger.info(message)
        return

    message = f"{message} | response_error: {response_error}"
    with sentry_sdk.new_scope() as scope:
        scope.fingerprint = [
            HTTP_ERROR_FINGERPRINT_PREFIX,
            request.method,
            http_route,
            str(status),
        ]
        scope.set_context(
            RESPONSE_CONTEXT, {"status_code": status, "error": response_error}
        )
        if status >= HTTP_500_INTERNAL_SERVER_ERROR:
            if getattr(request.state, ERROR_REPORTED_STATE, False):
                logger.warning(message)
            else:
                logger.error(message)
            return
        logger.warning(message)
        # The rate limiter already sends its own Sentry warning per rejection.
        if status == HTTP_429_TOO_MANY_REQUESTS:
            return
        if not _claim_client_error_report((request.method, http_route, status)):
            return
        sentry_sdk.capture_message(
            f"HTTP {status} {request.method} {http_route}", level="warning"
        )


async def _log_http_request(
    request: Request, call_next: RequestResponseEndpoint
) -> Response:
    start_time = time.time()
    method = request.method
    raw_path = request.url.path
    metrics_enabled = raw_path not in SILENT_LOG_PATHS
    request_body_size = _resolve_request_body_size(request)

    span = trace.get_current_span()
    if span.is_recording():
        span.set_attribute(HTTP_REQUEST_BODY_SIZE, request_body_size)

    if sentry_sdk.get_client().is_active():
        sentry_sdk.set_tag(HTTP_METHOD, method)
        if request_id := correlation_id.get():
            sentry_sdk.set_tag(CORRELATION_ID, request_id)

    try:
        response = await call_next(request)
    except Exception:
        duration_ms = (time.time() - start_time) * 1000
        status = 500
        http_route = _resolve_http_route(request)
        if sentry_sdk.get_client().is_active():
            sentry_sdk.set_tag(HTTP_ROUTE, http_route)
            sentry_sdk.set_tag(HTTP_STATUS_CODE, str(status))
        if http_route == UNMATCHED_ROUTE:
            record_unmatched_request(method=method)
        elif metrics_enabled:
            record_http_request(
                method=method,
                http_route=http_route,
                status=status,
                duration_ms=duration_ms,
                request_body_size=request_body_size,
            )
        logger.warning(
            f"[_log_http_request] {method} {raw_path} - {status} unhandled exception "
            f"[{duration_ms:.2f}ms] | correlation_id: {correlation_id.get()}"
        )
        raise

    duration_ms = (time.time() - start_time) * 1000
    status = response.status_code
    http_route = _resolve_http_route(request)

    if sentry_sdk.get_client().is_active():
        sentry_sdk.set_tag(HTTP_ROUTE, http_route)
        sentry_sdk.set_tag(HTTP_STATUS_CODE, str(status))

    if http_route == UNMATCHED_ROUTE:
        record_unmatched_request(method=method)
    elif metrics_enabled:
        response_error = (
            await _read_response_error(response)
            if status >= HTTP_ERROR_STATUS_THRESHOLD
            else None
        )
        _log_request_outcome(
            request,
            http_route=http_route,
            status=status,
            response_error=response_error,
            message=(
                f"[_log_http_request] {method} {raw_path} - {status} [{duration_ms:.2f}ms] "
                f"| request_body_size: {request_body_size}B "
                f"| correlation_id: {correlation_id.get()}"
            ),
        )
        record_http_request(
            method=method,
            http_route=http_route,
            status=status,
            duration_ms=duration_ms,
            request_body_size=request_body_size,
        )

    return response
