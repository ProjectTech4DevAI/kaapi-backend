import logging
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.testclient import TestClient
from sentry_sdk.types import Event
from sqlalchemy.exc import OperationalError, ProgrammingError, SQLAlchemyError
from starlette.requests import Request

from app.core import middleware
from app.core.config import settings
from app.core.exception_handlers import (
    DB_ERROR_DETAIL,
    DB_UNAVAILABLE_DETAIL,
    GENERIC_ERROR_DETAIL,
    register_exception_handlers,
)
from app.core.middleware import _resolve_request_body_size, http_request_logger
from app.core.telemetry import metrics


def _active_sentry() -> MagicMock:
    fake = MagicMock()
    fake.get_client.return_value.is_active.return_value = True
    return fake


def _request(
    path: str,
    method: str = "GET",
    route: str | None = None,
    content_length: str | None = None,
) -> MagicMock:
    req = MagicMock()
    req.url.path = path
    req.method = method
    req.scope = {"route": SimpleNamespace(path=route)} if route else {}
    req.headers = {"content-length": content_length} if content_length else {}
    return req


def _metric_names(fake: MagicMock) -> list[str]:
    calls = list(fake.metrics.count.call_args_list) + list(
        fake.metrics.distribution.call_args_list
    )
    return [c.kwargs["name"] for c in calls]


@pytest.fixture
def non_recording_span():
    span = MagicMock()
    span.is_recording.return_value = False
    with patch.object(middleware.trace, "get_current_span", return_value=span):
        yield span


class TestHttpRequestMetrics:
    async def _run(self, request, call_next, fake):
        with (
            patch.object(middleware, "sentry_sdk", fake),
            patch.object(metrics, "sentry_sdk", fake),
        ):
            return await middleware._log_http_request(request, call_next)

    @pytest.mark.asyncio
    async def test_success_emits_traffic_and_latency(self, non_recording_span):
        fake = _active_sentry()
        request = _request("/api/v1/items", route="/api/v1/items")
        call_next = AsyncMock(return_value=SimpleNamespace(status_code=200))

        await self._run(request, call_next, fake)

        names = _metric_names(fake)
        assert "http.server.request.count" in names
        assert "http.server.request.duration" in names
        assert "http.server.request.error" not in names

    @pytest.mark.asyncio
    async def test_client_error_status_emits_error_metric(self, non_recording_span):
        fake = _active_sentry()
        request = _request("/api/v1/items", route="/api/v1/items")
        call_next = AsyncMock(
            return_value=StreamingResponse(iter([b"{}"]), status_code=404)
        )

        await self._run(request, call_next, fake)

        error_calls = [
            c
            for c in fake.metrics.count.call_args_list
            if c.kwargs["name"] == "http.server.request.error"
        ]
        assert len(error_calls) == 1
        assert error_calls[0].kwargs["attributes"]["http.status_code"] == "404"

    @pytest.mark.asyncio
    async def test_unhandled_exception_counts_500_and_reraises(
        self, non_recording_span
    ):
        fake = _active_sentry()
        request = _request("/api/v1/items", route="/api/v1/items")
        call_next = AsyncMock(side_effect=ValueError("boom"))

        with pytest.raises(ValueError):
            await self._run(request, call_next, fake)

        error_calls = [
            c
            for c in fake.metrics.count.call_args_list
            if c.kwargs["name"] == "http.server.request.error"
        ]
        assert len(error_calls) == 1
        assert error_calls[0].kwargs["attributes"]["http.status_code"] == "500"

    @pytest.mark.asyncio
    async def test_health_path_excluded_from_metrics(self, non_recording_span):
        fake = _active_sentry()
        request = _request("/health", route="/health")
        call_next = AsyncMock(return_value=SimpleNamespace(status_code=200))

        await self._run(request, call_next, fake)

        fake.metrics.count.assert_not_called()
        fake.metrics.distribution.assert_not_called()

    @pytest.mark.asyncio
    async def test_route_template_used_as_metric_tag(self, non_recording_span):
        fake = _active_sentry()
        request = _request("/api/v1/items/42", route="/api/v1/items/{item_id}")
        call_next = AsyncMock(return_value=SimpleNamespace(status_code=200))

        await self._run(request, call_next, fake)

        count_call = next(
            c
            for c in fake.metrics.count.call_args_list
            if c.kwargs["name"] == "http.server.request.count"
        )
        assert (
            count_call.kwargs["attributes"]["http.route"] == "/api/v1/items/{item_id}"
        )


def _build_request(headers: dict[str, str] | None = None) -> Request:
    raw_headers = [
        (key.lower().encode(), value.encode()) for key, value in (headers or {}).items()
    ]
    return Request(
        {
            "type": "http",
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "server": ("testserver", 80),
            "path": "/api/v1/probe",
            "raw_path": b"/api/v1/probe",
            "query_string": b"",
            "root_path": "",
            "headers": raw_headers,
            "route": SimpleNamespace(path="/api/v1/probe"),
        }
    )


class TestUnmatchedRoute:
    @pytest.mark.asyncio
    async def test_unrouted_request_emits_only_unmatched_counter(
        self, non_recording_span: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        fake = _active_sentry()
        request = _request("/wp-admin/setup.php", route=None)
        call_next = AsyncMock(return_value=SimpleNamespace(status_code=404))

        with (
            patch.object(middleware, "sentry_sdk", fake),
            patch.object(metrics, "sentry_sdk", fake),
            caplog.at_level(logging.INFO, logger="http_request_logger"),
        ):
            await middleware._log_http_request(request, call_next)

        assert _metric_names(fake) == ["http.server.request.unmatched"]
        assert fake.metrics.count.call_args.kwargs["attributes"] == {
            "http.method": "GET"
        }
        assert not [r for r in caplog.records if "_log_http_request" in r.message]


class TestResolveRequestBodySize:
    def test_reads_content_length_header(self) -> None:
        request = _build_request({"content-length": "512"})
        assert _resolve_request_body_size(request) == 512

    def test_missing_header_is_zero(self) -> None:
        assert _resolve_request_body_size(_build_request()) == 0

    def test_empty_header_is_zero(self) -> None:
        request = _build_request({"content-length": ""})
        assert _resolve_request_body_size(request) == 0

    @pytest.mark.parametrize("value", ["chunked", "12.5", "-"])
    def test_malformed_header_is_zero(self, value: str) -> None:
        request = _build_request({"content-length": value})
        assert _resolve_request_body_size(request) == 0


class TestAccessLogLine:
    def test_logs_body_size_and_correlation_id(
        self, client: TestClient, caplog: pytest.LogCaptureFixture
    ) -> None:
        payload = b"0123456789abcdef"

        with caplog.at_level(logging.INFO, logger="http_request_logger"):
            response = client.patch("/api/v1/users/me", content=payload)

        assert response.status_code == 401
        line = next(
            record.getMessage()
            for record in caplog.records
            if record.name == "http_request_logger"
        )
        assert "PATCH /api/v1/users/me - 401" in line
        assert "| request_body_size: 16B |" in line
        assert re.search(r"correlation_id: [0-9a-f]{32}( |$)", line)

    def test_logs_zero_for_bodyless_request(
        self, client: TestClient, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO, logger="http_request_logger"):
            client.get("/api/v1/users/me")

        line = next(
            record.getMessage()
            for record in caplog.records
            if record.name == "http_request_logger"
        )
        assert "| request_body_size: 0B |" in line


class TestBodySizeSpanAttribute:
    @pytest.mark.asyncio
    async def test_recording_span_records_body_size(self) -> None:
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )

        from app.core.middleware import _log_http_request

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer(__name__)

        async def call_next(_: Request) -> Response:
            return Response(status_code=200)

        request = _build_request({"content-length": "2048"})
        with trace.use_span(tracer.start_span("test-request"), end_on_exit=True):
            await _log_http_request(request, call_next)

        (span,) = exporter.get_finished_spans()
        assert span.attributes is not None
        assert span.attributes["http.request.body.size"] == 2048

    @pytest.mark.asyncio
    async def test_mock_recording_span_and_sentry_get_constant_keys(self) -> None:
        from asgi_correlation_id import correlation_id

        from app.core.middleware import _log_http_request
        from app.core.telemetry.constants import (
            CORRELATION_ID,
            HTTP_METHOD,
            HTTP_REQUEST_BODY_SIZE,
        )

        span = MagicMock()
        span.is_recording.return_value = True
        fake = _active_sentry()

        async def call_next(_: Request) -> Response:
            return Response(status_code=200)

        token = correlation_id.set("req-123")
        try:
            with (
                patch.object(middleware.trace, "get_current_span", return_value=span),
                patch.object(middleware, "sentry_sdk", fake),
                patch.object(metrics, "sentry_sdk", fake),
            ):
                await _log_http_request(
                    _build_request({"content-length": "64"}), call_next
                )
        finally:
            correlation_id.reset(token)

        span.set_attribute.assert_any_call(HTTP_REQUEST_BODY_SIZE, 64)
        fake.set_tag.assert_any_call(HTTP_METHOD, "POST")
        fake.set_tag.assert_any_call(CORRELATION_ID, "req-123")


class TestSentryBodySizeMetric:
    @pytest.mark.asyncio
    async def test_emits_body_size_distribution(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import sentry_sdk

        from app.core.middleware import _log_http_request

        distributions: list[tuple[str, float, str | None]] = []

        class ActiveClient:
            def is_active(self) -> bool:
                return True

            def get_integration(self, _: object) -> None:
                return None

        monkeypatch.setattr(sentry_sdk, "get_client", lambda: ActiveClient())
        monkeypatch.setattr(
            sentry_sdk.metrics,
            "distribution",
            lambda name, value, unit=None, attributes=None: distributions.append(
                (name, value, unit)
            ),
        )
        monkeypatch.setattr(
            sentry_sdk.metrics, "count", lambda name, value, attributes=None: None
        )

        async def call_next(_: Request) -> Response:
            return Response(status_code=200)

        request = _build_request({"content-length": "4096"})
        await _log_http_request(request, call_next)

        body_size_metrics = [m for m in distributions if m[0].endswith("body.size")]
        assert body_size_metrics == [("http.server.request.body.size", 4096, "byte")]

    @pytest.mark.asyncio
    async def test_no_metrics_when_sentry_inactive(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import sentry_sdk

        from app.core.middleware import _log_http_request

        emitted: list[str] = []

        class InactiveClient:
            def is_active(self) -> bool:
                return False

            def get_integration(self, _: object) -> None:
                return None

        monkeypatch.setattr(sentry_sdk, "get_client", lambda: InactiveClient())
        monkeypatch.setattr(
            sentry_sdk.metrics,
            "distribution",
            lambda name, *a, **kw: emitted.append(name),
        )

        async def call_next(_: Request) -> Response:
            return Response(status_code=200)

        await _log_http_request(_build_request({"content-length": "77"}), call_next)

        assert emitted == []


def _app_with_middleware(status_code: int, *, raise_it: bool) -> TestClient:
    app = FastAPI()
    register_exception_handlers(app)
    app.middleware("http")(http_request_logger)

    @app.get("/items/{item_id}")
    def item(item_id: int) -> JSONResponse:
        if raise_it:
            raise HTTPException(status_code=status_code, detail="nope")
        return JSONResponse(status_code=status_code, content={"error": "down"})

    return TestClient(app, raise_server_exceptions=False)


class TestMiddlewareSentryIssues:
    def test_repeated_client_error_is_throttled_per_route_and_status(
        self, sentry_events: list[Event]
    ) -> None:
        client = _app_with_middleware(404, raise_it=True)

        responses = [client.get(f"/items/{item_id}") for item_id in (1, 2, 3)]

        assert all(r.status_code == 404 for r in responses)
        assert len(sentry_events) == 1

    def test_client_error_reported_again_after_window(
        self, sentry_events: list[Event]
    ) -> None:
        client = _app_with_middleware(404, raise_it=True)

        with patch.object(settings, "SENTRY_4XX_THROTTLE_SECONDS_PER_WORKER", 0):
            client.get("/items/1")
            client.get("/items/2")

        assert len(sentry_events) == 2

    def test_client_error_raises_warning_issue_grouped_by_route(
        self, sentry_events: list[Event]
    ) -> None:
        client = _app_with_middleware(404, raise_it=True)
        response = client.get("/items/1")

        assert response.json()["error"] == "nope"
        assert len(sentry_events) == 1
        event = sentry_events[0]
        assert event["level"] == "warning"
        assert event["fingerprint"] == ["http-error", "GET", "/items/{item_id}", "404"]
        assert event["contexts"]["response"] == {"status_code": 404, "error": "nope"}

    def test_server_error_reported_by_handler_is_not_duplicated(
        self, sentry_events: list[Event]
    ) -> None:
        _app_with_middleware(502, raise_it=True).get("/items/1")

        assert len(sentry_events) == 1
        assert sentry_events[0]["level"] == "error"
        assert sentry_events[0]["contexts"]["response"] == {
            "status_code": 502,
            "error": "nope",
        }

    @pytest.mark.parametrize(
        ("exc", "status_code", "error"),
        [
            (
                OperationalError("SELECT", {}, Exception("conn refused")),
                503,
                DB_UNAVAILABLE_DETAIL,
            ),
            (
                ProgrammingError("SELECT", {}, Exception("bad sql")),
                500,
                DB_ERROR_DETAIL,
            ),
        ],
    )
    def test_db_server_error_reported_by_handler_is_not_duplicated(
        self,
        sentry_events: list[Event],
        exc: SQLAlchemyError,
        status_code: int,
        error: str,
    ) -> None:
        app = FastAPI()
        register_exception_handlers(app)
        app.middleware("http")(http_request_logger)

        @app.get("/db")
        def db() -> None:
            raise exc

        response = TestClient(app, raise_server_exceptions=False).get("/db")

        assert response.status_code == status_code
        assert len(sentry_events) == 1
        assert sentry_events[0]["level"] == "error"
        assert sentry_events[0]["contexts"]["response"] == {
            "status_code": status_code,
            "error": error,
        }

    def test_server_error_returned_without_handler_raises_error_issue(
        self, sentry_events: list[Event]
    ) -> None:
        _app_with_middleware(503, raise_it=False).get("/items/1")

        assert len(sentry_events) == 1
        event = sentry_events[0]
        assert event["level"] == "error"
        assert event["fingerprint"] == ["http-error", "GET", "/items/{item_id}", "503"]
        assert event["contexts"]["response"] == {"status_code": 503, "error": "down"}

    def test_success_raises_no_issue(self, sentry_events: list[Event]) -> None:
        _app_with_middleware(200, raise_it=False).get("/items/1")

        assert sentry_events == []

    def test_plain_text_error_body_is_captured_and_still_sent(
        self, sentry_events: list[Event]
    ) -> None:
        app = FastAPI()
        app.middleware("http")(http_request_logger)

        @app.get("/text")
        def text() -> PlainTextResponse:
            return PlainTextResponse("bad input", status_code=400)

        response = TestClient(app).get("/text")

        assert response.text == "bad input"
        assert sentry_events[0]["contexts"]["response"]["error"] == "bad input"

    def test_rate_limited_response_raises_no_issue(
        self, sentry_events: list[Event]
    ) -> None:
        response = _app_with_middleware(429, raise_it=True).get("/items/1")

        assert response.status_code == 429
        assert sentry_events == []

    def test_unhandled_exception_through_middleware_reports_one_event(
        self, sentry_events: list[Event]
    ) -> None:
        app = FastAPI()
        register_exception_handlers(app)
        app.middleware("http")(http_request_logger)

        @app.get("/boom")
        def boom() -> None:
            raise ValueError("boom")

        response = TestClient(app, raise_server_exceptions=False).get("/boom")

        assert response.status_code == 500
        assert len(sentry_events) == 1
        assert sentry_events[0]["contexts"]["response"]["error"] == GENERIC_ERROR_DETAIL
