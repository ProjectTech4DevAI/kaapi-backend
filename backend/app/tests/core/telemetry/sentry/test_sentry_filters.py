from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import sentry_sdk
from celery import Celery
from sentry_sdk.integrations.celery import CeleryIntegration
from sentry_sdk.types import Event, Hint

from app.core.telemetry.sentry import filters as sentry_filters
from app.models.guardrails.request import GuardrailsRequest
from app.models.llm.request import LLMCallRequest

LLM_JOB_TASK = "app.celery.tasks.job_execution.run_llm_job"
GUARDRAILS_JOB_TASK = "app.celery.tasks.job_execution.run_guardrails_job"
UNRELATED_TASK = "app.celery.tasks.some_module.some_future_job"

JOB_ID = "b9ce6621-9b5a-45c4-969f-df7613ff7dc4"

SENTINEL_QUERY = "SENTINEL_QUERY"
SENTINEL_TEXT = "SENTINEL_TEXT"
SENTINEL_METADATA = "SENTINEL_METADATA"
SENTINEL_CALLBACK = "SENTINEL_CALLBACK"
SENTINEL_INSTRUCTIONS = "SENTINEL_INSTRUCTIONS"
SENTINEL_TEMPLATE = "SENTINEL_TEMPLATE"
SENTINELS = (
    SENTINEL_QUERY,
    SENTINEL_TEXT,
    SENTINEL_METADATA,
    SENTINEL_CALLBACK,
    SENTINEL_INSTRUCTIONS,
    SENTINEL_TEMPLATE,
)


class TestBeforeSendErrorFilter:
    def test_drops_probe_scanner_event(self) -> None:
        event = {"transaction": "GET", "request": {"url": "http://x/health"}}
        assert sentry_filters.before_send_error_filter(event, {}) is None

    def test_scrubs_pii_when_send_default_pii_off(self) -> None:
        event = {
            "transaction": "POST /api/v1/llm/generate",
            "request": {
                "url": "http://x/api/v1/llm/generate",
                "headers": {
                    "Authorization": "Bearer secret",
                    "Cookie": "session=abc",
                    "Set-Cookie": "session=abc",
                    "X-API-KEY": "sk-123",
                    "User-Agent": "curl/8",
                },
                "query_string": "token=secret",
                "cookies": {"session": "abc"},
                "data": {"password": "hunter2"},
            },
        }
        with patch.object(sentry_filters.settings, "SENTRY_SEND_DEFAULT_PII", False):
            result = sentry_filters.before_send_error_filter(event, {})

        assert result is event
        headers = result["request"]["headers"]
        assert headers["Authorization"] == sentry_filters._REDACTED
        assert headers["Cookie"] == sentry_filters._REDACTED
        assert headers["Set-Cookie"] == sentry_filters._REDACTED
        assert headers["X-API-KEY"] == sentry_filters._REDACTED
        assert headers["User-Agent"] == "curl/8"
        assert result["request"]["query_string"] == sentry_filters._REDACTED
        assert result["request"]["cookies"] == sentry_filters._REDACTED
        assert result["request"]["data"] == sentry_filters._REDACTED

    def test_passes_normal_event_through(self) -> None:
        event = {
            "transaction": "POST /api/v1/llm/generate",
            "request": {
                "url": "http://x/api/v1/llm/generate",
                "headers": {"User-Agent": "curl/8"},
            },
        }
        with patch.object(sentry_filters.settings, "SENTRY_SEND_DEFAULT_PII", False):
            result = sentry_filters.before_send_error_filter(event, {})

        assert result is event
        assert result["request"]["headers"]["User-Agent"] == "curl/8"

    def test_keeps_headers_when_send_default_pii_on(self) -> None:
        event = {
            "transaction": "POST /api/v1/llm/generate",
            "request": {
                "url": "http://x/api/v1/llm/generate",
                "headers": {"Authorization": "Bearer secret"},
                "cookies": {"session": "abc"},
            },
        }
        with patch.object(sentry_filters.settings, "SENTRY_SEND_DEFAULT_PII", True):
            result = sentry_filters.before_send_error_filter(event, {})

        assert result["request"]["headers"]["Authorization"] == "Bearer secret"
        assert result["request"]["cookies"] == {"session": "abc"}

    def test_returns_event_on_internal_exception(self) -> None:
        bad_event = MagicMock()
        bad_event.get.side_effect = RuntimeError("malformed")

        assert sentry_filters.before_send_error_filter(bad_event, {}) is bad_event

    def test_scrubs_request_body_when_send_default_pii_on(self) -> None:
        event = {
            "transaction": "POST /api/v1/llm/generate",
            "request": {
                "url": "http://x/api/v1/llm/generate",
                "data": {"query": {"input": "what is my aadhaar number"}},
            },
        }
        with patch.object(sentry_filters.settings, "SENTRY_SEND_DEFAULT_PII", True):
            result = sentry_filters.before_send_error_filter(event, {})

        assert result["request"]["data"] == sentry_filters._REDACTED

    def test_scrubs_genai_content_from_error_event(self) -> None:
        event = {
            "transaction": "POST /api/v1/llm/generate",
            "contexts": {
                "trace": {
                    "data": {
                        "gen_ai.request.messages": [{"content": "user secret"}],
                        "gen_ai.response.text": "model answer",
                        "gen_ai.request.model": "gpt-4o",
                    }
                }
            },
        }
        with patch.object(sentry_filters.settings, "SENTRY_SEND_DEFAULT_PII", False):
            result = sentry_filters.before_send_error_filter(event, {})

        data = result["contexts"]["trace"]["data"]
        assert "gen_ai.request.messages" not in data
        assert "gen_ai.response.text" not in data
        assert data["gen_ai.request.model"] == "gpt-4o"


class TestScrubGenaiContent:
    def test_drops_content_keys_and_unpacked_subkeys(self) -> None:
        payload = {
            "gen_ai.request.messages": ["hi"],
            "gen_ai.request.messages.0.content": "hi",
            "gen_ai.response.text": "hello",
            "ai.input_messages": ["hi"],
            "langfuse.trace.output": "hello",
            "gen_ai.usage.total_tokens": 42,
        }
        sentry_filters.scrub_genai_content(payload)

        assert payload == {"gen_ai.usage.total_tokens": 42}

    def test_is_case_insensitive(self) -> None:
        payload = {"GEN_AI.Response.Text": "hello"}
        sentry_filters.scrub_genai_content(payload)

        assert payload == {}

    def test_walks_nested_lists_and_dicts(self) -> None:
        payload = {
            "spans": [
                {"data": {"gen_ai.response.text": "hello", "gen_ai.system": "openai"}}
            ]
        }
        sentry_filters.scrub_genai_content(payload)

        assert payload["spans"][0]["data"] == {"gen_ai.system": "openai"}

    def test_stops_at_max_depth(self) -> None:
        deepest: dict = {"gen_ai.response.text": "hello"}
        payload: dict = deepest
        for _ in range(sentry_filters._GENAI_SCRUB_MAX_DEPTH + 2):
            payload = {"nested": payload}

        sentry_filters.scrub_genai_content(payload)

        assert deepest == {"gen_ai.response.text": "hello"}


class TestBeforeSendTransactionFilter:
    def test_scrubs_genai_content_from_spans(self) -> None:
        event = {
            "transaction": "POST /api/v1/llm/generate",
            "spans": [
                {
                    "op": "gen_ai.chat",
                    "description": "chat gpt-4o",
                    "data": {
                        "gen_ai.request.messages": [{"content": "user secret"}],
                        "gen_ai.response.text": "model answer",
                        "gen_ai.usage.total_tokens": 12,
                    },
                }
            ],
        }
        result = sentry_filters.before_send_transaction_filter(event, {})

        assert result is not None
        span_data = result["spans"][0]["data"]
        assert span_data == {"gen_ai.usage.total_tokens": 12}

    def test_keeps_gen_ai_span_itself(self) -> None:
        event = {
            "transaction": "POST /api/v1/llm/generate",
            "spans": [{"op": "gen_ai.chat", "description": "chat gpt-4o", "data": {}}],
        }
        result = sentry_filters.before_send_transaction_filter(event, {})

        assert result is not None
        assert len(result["spans"]) == 1


class TestBeforeSendLogFilter:
    def test_scrubs_genai_attributes(self) -> None:
        log = {
            "body": "[execute] done",
            "attributes": {
                "gen_ai.response.text": "model answer",
                "org_id": "1",
            },
        }
        assert sentry_filters.before_send_log_filter(log, {}) is log
        assert log["attributes"] == {"org_id": "1"}

    def test_returns_log_on_internal_exception(self) -> None:
        bad_log = MagicMock()
        bad_log.get.side_effect = RuntimeError("malformed")

        assert sentry_filters.before_send_log_filter(bad_log, {}) is bad_log


class TestGenaiPrivacyIntegrations:
    def test_all_returned_integrations_disable_prompts(self) -> None:
        integrations = sentry_filters.genai_privacy_integrations()

        assert integrations
        assert all(i.include_prompts is False for i in integrations)

    def test_skips_integrations_whose_sdk_is_missing(self) -> None:
        with patch.object(
            sentry_filters,
            "_GENAI_INTEGRATIONS",
            (("app.core.does_not_exist", "MissingIntegration"),),
        ):
            assert sentry_filters.genai_privacy_integrations() == []


class TestCeleryJobKwargsRedaction:
    @staticmethod
    def _event_with_celery_job(
        task_name: str, kwargs: dict[str, Any], args: list[Any] | None = None
    ) -> dict[str, Any]:
        return {
            "extra": {
                "celery-job": {
                    "task_name": task_name,
                    "args": args or [],
                    "kwargs": kwargs,
                }
            }
        }

    @pytest.mark.parametrize(
        ("task_name", "request_data"),
        [
            (LLM_JOB_TASK, {"query": {"input": "my number is 919611188278"}}),
            (
                GUARDRAILS_JOB_TASK,
                {
                    "text": "my number is 919611188278",
                    "config": [{"type": "pii_remover"}],
                    "request_metadata": {"phone": "919611188278"},
                },
            ),
            (UNRELATED_TASK, {"anything": "at all"}),
        ],
    )
    def test_redacts_request_data_for_any_task(
        self, task_name: str, request_data: dict[str, Any]
    ) -> None:
        event = self._event_with_celery_job(task_name, {"request_data": request_data})

        result = sentry_filters.before_send_error_filter(event, {})

        assert result["extra"]["celery-job"]["kwargs"] == {
            "request_data": sentry_filters._REDACTED
        }

    def test_redacts_list_kwargs_and_keeps_scalars(self) -> None:
        scalars = {
            "job_id": JOB_ID,
            "project_id": 1,
            "organization_id": 2,
            "trace_id": "trace-1",
            "callback_url": "https://example.org/hook",
            "parent_id": None,
        }
        event = self._event_with_celery_job(
            UNRELATED_TASK, {**scalars, "voices": ["Kore", "Puck"]}
        )

        result = sentry_filters.before_send_error_filter(event, {})

        assert result["extra"]["celery-job"]["kwargs"] == {
            **scalars,
            "voices": sentry_filters._REDACTED,
        }

    def test_redacts_non_scalar_args(self) -> None:
        event = self._event_with_celery_job(
            UNRELATED_TASK, {}, args=[JOB_ID, {"text": "secret"}, ["secret"], 7]
        )

        result = sentry_filters.before_send_error_filter(event, {})

        assert result["extra"]["celery-job"]["args"] == [
            JOB_ID,
            sentry_filters._REDACTED,
            sentry_filters._REDACTED,
            7,
        ]

    def test_transaction_filter_redacts_kwargs(self) -> None:
        event = self._event_with_celery_job(
            LLM_JOB_TASK,
            {"job_id": JOB_ID, "request_data": {"query": {"input": "secret"}}},
        )

        result = sentry_filters.before_send_transaction_filter(event, {})

        assert result["extra"]["celery-job"]["kwargs"] == {
            "job_id": JOB_ID,
            "request_data": sentry_filters._REDACTED,
        }

    def test_passes_through_events_without_celery_job(self) -> None:
        event = {"message": "some unrelated error"}

        assert sentry_filters.before_send_error_filter(event, {}) is event


@pytest.fixture
def filtered_celery_events() -> Iterator[dict[str, list[Event]]]:
    """Real Sentry client with CeleryIntegration, recording what the filters would ship."""
    recorded: dict[str, list[Event]] = {"error": [], "transaction": []}

    def _record_error(event: Event, hint: Hint) -> None:
        result = sentry_filters.before_send_error_filter(event, hint)
        if result is not None:
            recorded["error"].append(result)

    def _record_transaction(event: Event, hint: Hint) -> None:
        result = sentry_filters.before_send_transaction_filter(event, hint)
        if result is not None:
            recorded["transaction"].append(result)

    sentry_sdk.init(
        dsn="https://public@sentry.invalid/1",
        traces_sample_rate=1.0,
        default_integrations=False,
        auto_enabling_integrations=False,
        # Matches init_sentry; otherwise stack frames carry the kwargs as local variables.
        include_local_variables=False,
        integrations=[CeleryIntegration()],
        before_send=_record_error,
        before_send_transaction=_record_transaction,
    )
    yield recorded
    sentry_sdk.get_global_scope().set_client(None)


class TestCeleryJobRedactionThroughSdk:
    """The SDK flattens deep kwargs to strings before before_send, which hand-built events miss."""

    @staticmethod
    def _request_data_by_task() -> dict[str, dict[str, Any]]:
        callback_url = f"https://example.org/hook/{SENTINEL_CALLBACK}"
        request_metadata = {"phone": SENTINEL_METADATA}
        completion = {
            "provider": "openai",
            "type": "text",
            "params": {"model": "gpt-4o-mini", "instructions": SENTINEL_INSTRUCTIONS},
        }
        return {
            LLM_JOB_TASK: LLMCallRequest(
                query={"input": SENTINEL_QUERY},
                config={
                    "blob": {
                        "completion": completion,
                        "prompt_template": {
                            "template": f"{SENTINEL_TEMPLATE} {{{{input}}}}"
                        },
                    }
                },
                callback_url=callback_url,
                request_metadata=request_metadata,
            ).model_dump(mode="json"),
            GUARDRAILS_JOB_TASK: GuardrailsRequest(
                text=SENTINEL_TEXT,
                config=[{"type": "pii_remover"}],
                callback_url=callback_url,
                request_metadata=request_metadata,
            ).model_dump(mode="json"),
        }

    def test_no_user_content_in_task_events(
        self, filtered_celery_events: dict[str, list[Event]]
    ) -> None:
        # set_as_current=False: a throwaway app must not become the worker's default Celery app.
        celery = Celery(
            "t",
            broker="memory://",
            backend="cache+memory://",
            set_as_current=False,
        )
        celery.conf.task_always_eager = True

        def _run(fail: bool, **_kwargs: object) -> None:
            if fail:
                raise ValueError("boom")

        request_data_by_task = self._request_data_by_task()
        # Guards against a model rename silently dropping a sentinel from the payloads.
        assert all(s in repr(request_data_by_task) for s in SENTINELS)

        for task_name, request_data in request_data_by_task.items():
            task = celery.task(name=task_name)(_run)
            for fail in (False, True):
                task.apply_async(
                    kwargs={
                        "job_id": JOB_ID,
                        "request_data": request_data,
                        "fail": fail,
                    }
                )
        sentry_sdk.flush()

        for events in filtered_celery_events.values():
            jobs = [
                event["extra"]["celery-job"]
                for event in events
                if "celery-job" in event.get("extra", {})
            ]
            assert {job["task_name"] for job in jobs} == {
                LLM_JOB_TASK,
                GUARDRAILS_JOB_TASK,
            }
            for job in jobs:
                assert job["kwargs"]["job_id"] == JOB_ID
                assert job["kwargs"]["request_data"] == sentry_filters._REDACTED
            for event in events:
                leaked = [s for s in SENTINELS if s in repr(event)]
                assert leaked == []
