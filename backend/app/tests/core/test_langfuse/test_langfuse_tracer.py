"""Unit tests for LangfuseTracer class (Langfuse v4 SDK)."""

import pytest
from unittest.mock import MagicMock, patch

from app.core.langfuse.langfuse import LangfuseTracer


@pytest.fixture
def valid_credentials() -> dict:
    def _create(**overrides) -> dict:
        defaults = {
            "public_key": "pk-test-123",
            "secret_key": "sk-test-456",
            "host": "https://langfuse.example.com",
        }
        return {**defaults, **overrides}

    return _create()


def make_langfuse_mock() -> tuple[MagicMock, MagicMock, MagicMock]:
    """Build a mock v4 Langfuse client plus its root span and generation.

    v4 flow: ``client.start_observation(as_type="span")`` -> root span;
    ``root.start_observation(as_type="generation")`` -> generation. Trace-level
    attributes are written via ``root._otel_span.set_attributes(...)`` (auto-mocked).
    """
    client = MagicMock()
    root_span = MagicMock()
    root_span.trace_id = "trace-abc123"
    generation = MagicMock()
    root_span.start_observation.return_value = generation
    client.start_observation.return_value = root_span
    # No prior traces by default (session resume returns empty)
    client.api.trace.list.return_value.data = []
    return client, root_span, generation


class TestLangfuseTracerInit:
    """Tests for LangfuseTracer initialization."""

    def test_no_credentials_sets_langfuse_to_none(self) -> None:
        tracer = LangfuseTracer(credentials=None)
        assert tracer.langfuse is None
        assert tracer.trace is None
        assert tracer.generation is None

    def test_empty_credentials_sets_langfuse_to_none(self) -> None:
        tracer = LangfuseTracer(credentials={})
        assert tracer.langfuse is None

    def test_missing_public_key_sets_langfuse_to_none(self) -> None:
        tracer = LangfuseTracer(
            credentials={"secret_key": "sk", "host": "https://x.com"}
        )
        assert tracer.langfuse is None

    def test_missing_secret_key_sets_langfuse_to_none(self) -> None:
        tracer = LangfuseTracer(
            credentials={"public_key": "pk", "host": "https://x.com"}
        )
        assert tracer.langfuse is None

    def test_missing_host_sets_langfuse_to_none(self) -> None:
        tracer = LangfuseTracer(credentials={"public_key": "pk", "secret_key": "sk"})
        assert tracer.langfuse is None

    @patch("app.core.langfuse.langfuse.Langfuse")
    def test_langfuse_exception_sets_langfuse_to_none(
        self, mock_langfuse_class: MagicMock, valid_credentials: dict
    ) -> None:
        mock_langfuse_class.side_effect = Exception("Connection failed")
        tracer = LangfuseTracer(credentials=valid_credentials)
        assert tracer.langfuse is None

    @patch("app.core.langfuse.langfuse.Langfuse")
    def test_session_resume_failure_keeps_tracer_enabled(
        self, mock_langfuse_class: MagicMock, valid_credentials: dict
    ) -> None:
        client, _, _ = make_langfuse_mock()
        client.api.trace.list.side_effect = Exception("Network error")
        mock_langfuse_class.return_value = client

        tracer = LangfuseTracer(credentials=valid_credentials, response_id="resp-123")

        assert tracer.langfuse is not None

    @patch("app.core.langfuse.langfuse.Langfuse")
    def test_resumes_session_from_existing_traces(
        self, mock_langfuse_class: MagicMock, valid_credentials: dict
    ) -> None:
        existing_trace = MagicMock()
        existing_trace.session_id = "existing-session-456"

        client, _, _ = make_langfuse_mock()
        client.api.trace.list.return_value.data = [existing_trace]
        mock_langfuse_class.return_value = client

        tracer = LangfuseTracer(credentials=valid_credentials, response_id="resp-123")

        assert tracer.session_id == "existing-session-456"
        client.api.trace.list.assert_called_once_with(tags="resp-123")


class TestLangfuseTracerMethodsDisabled:
    """Tests that methods are no-ops when Langfuse is disabled."""

    def test_start_trace_is_noop(self) -> None:
        tracer = LangfuseTracer(credentials=None)
        tracer.start_trace(name="test", input={"question": "hello"})
        assert tracer.trace is None

    def test_start_generation_is_noop(self) -> None:
        tracer = LangfuseTracer(credentials=None)
        tracer.start_generation(name="test", input={"question": "hello"})
        assert tracer.generation is None

    def test_end_generation_is_noop(self) -> None:
        tracer = LangfuseTracer(credentials=None)
        tracer.end_generation(output={"response": "world"})

    def test_update_trace_is_noop(self) -> None:
        tracer = LangfuseTracer(credentials=None)
        tracer.update_trace(tags=["test"], output={"status": "success"})

    def test_log_error_is_noop(self) -> None:
        tracer = LangfuseTracer(credentials=None)
        tracer.log_error(error_message="Test error", response_id="resp-123")

    def test_flush_is_noop(self) -> None:
        tracer = LangfuseTracer(credentials=None)
        tracer.flush()


class TestLangfuseTracerMethodsFailure:
    """Tests that method failures are caught and don't propagate."""

    @patch("app.core.langfuse.langfuse.Langfuse")
    def test_start_trace_exception_is_caught(
        self, mock_langfuse_class: MagicMock, valid_credentials: dict
    ) -> None:
        client, _, _ = make_langfuse_mock()
        client.start_observation.side_effect = Exception("Trace creation failed")
        mock_langfuse_class.return_value = client

        tracer = LangfuseTracer(credentials=valid_credentials)
        tracer.start_trace(name="test", input={"q": "hello"})

        assert tracer.trace is None

    @patch("app.core.langfuse.langfuse.Langfuse")
    def test_start_generation_exception_is_caught(
        self, mock_langfuse_class: MagicMock, valid_credentials: dict
    ) -> None:
        client, root_span, _ = make_langfuse_mock()
        root_span.start_observation.side_effect = Exception("Generation failed")
        mock_langfuse_class.return_value = client

        tracer = LangfuseTracer(credentials=valid_credentials)
        tracer.start_trace(name="test", input={"q": "hello"})
        tracer.start_generation(name="gen", input={"q": "hello"})

        assert tracer.generation is None

    @patch("app.core.langfuse.langfuse.Langfuse")
    def test_end_generation_exception_is_caught(
        self, mock_langfuse_class: MagicMock, valid_credentials: dict
    ) -> None:
        client, _, generation = make_langfuse_mock()
        generation.update.side_effect = Exception("End failed")
        mock_langfuse_class.return_value = client

        tracer = LangfuseTracer(credentials=valid_credentials)
        tracer.start_trace(name="test", input={"q": "hello"})
        tracer.start_generation(name="gen", input={"q": "hello"})
        tracer.end_generation(output={"response": "world"})

    @patch("app.core.langfuse.langfuse.Langfuse")
    def test_update_trace_exception_is_caught(
        self, mock_langfuse_class: MagicMock, valid_credentials: dict
    ) -> None:
        client, root_span, _ = make_langfuse_mock()
        root_span.end.side_effect = Exception("Update failed")
        mock_langfuse_class.return_value = client

        tracer = LangfuseTracer(credentials=valid_credentials)
        tracer.start_trace(name="test", input={"q": "hello"})
        tracer.update_trace(tags=["test"], output={"status": "success"})

    @patch("app.core.langfuse.langfuse.Langfuse")
    def test_flush_exception_is_caught(
        self, mock_langfuse_class: MagicMock, valid_credentials: dict
    ) -> None:
        client, _, _ = make_langfuse_mock()
        client.flush.side_effect = Exception("Flush failed")
        mock_langfuse_class.return_value = client

        tracer = LangfuseTracer(credentials=valid_credentials)
        tracer.flush()

    @patch("app.core.langfuse.langfuse.Langfuse")
    def test_log_error_exception_is_caught(
        self, mock_langfuse_class: MagicMock, valid_credentials: dict
    ) -> None:
        client, root_span, generation = make_langfuse_mock()
        generation.update.side_effect = Exception("End failed")
        root_span.end.side_effect = Exception("Log error failed")
        mock_langfuse_class.return_value = client

        tracer = LangfuseTracer(credentials=valid_credentials)
        tracer.start_trace(name="test", input={"q": "hello"})
        tracer.start_generation(name="gen", input={"q": "hello"})
        tracer.log_error(error_message="Test error", response_id="resp-123")


class TestLangfuseTracerSuccess:
    """Tests for successful tracer operations."""

    @patch("app.core.langfuse.langfuse.Langfuse")
    def test_full_tracing_flow(
        self, mock_langfuse_class: MagicMock, valid_credentials: dict
    ) -> None:
        client, root_span, generation = make_langfuse_mock()
        mock_langfuse_class.return_value = client

        tracer = LangfuseTracer(credentials=valid_credentials)
        tracer.start_trace(name="test", input={"q": "hello"})
        tracer.start_generation(name="gen", input={"q": "hello"})
        tracer.end_generation(
            output={"response": "world"},
            usage={"input": 10, "output": 20, "total": 30},
            model="gpt-4",
        )
        tracer.update_trace(tags=["resp-123"], output={"status": "success"})
        tracer.flush()

        client.start_observation.assert_called_once()
        root_span.start_observation.assert_called_once()
        generation.update.assert_called_once()
        generation.end.assert_called_once()
        root_span.end.assert_called_once()
        client.flush.assert_called_once()

    @patch("app.core.langfuse.langfuse.Langfuse")
    def test_end_generation_converts_usage_to_usage_details(
        self, mock_langfuse_class: MagicMock, valid_credentials: dict
    ) -> None:
        client, _, generation = make_langfuse_mock()
        mock_langfuse_class.return_value = client

        tracer = LangfuseTracer(credentials=valid_credentials)
        tracer.start_trace(name="test", input={"q": "hello"})
        tracer.start_generation(name="gen", input={"q": "hello"})
        tracer.end_generation(
            output={"response": "world"},
            usage={"input": 10, "output": 20, "total": 30, "unit": "TOKENS"},
            model="gpt-4",
        )

        # v4 uses usage_details (int-only) and drops the v2 "unit" string field
        _, kwargs = generation.update.call_args
        assert kwargs["usage_details"] == {"input": 10, "output": 20, "total": 30}
        assert kwargs["model"] == "gpt-4"

    @patch("app.core.langfuse.langfuse.Langfuse")
    def test_start_generation_without_trace_is_noop(
        self, mock_langfuse_class: MagicMock, valid_credentials: dict
    ) -> None:
        client, _, _ = make_langfuse_mock()
        client.start_observation.side_effect = Exception("Trace failed")
        mock_langfuse_class.return_value = client

        tracer = LangfuseTracer(credentials=valid_credentials)
        tracer.start_trace(name="test", input={"q": "hello"})  # Fails
        assert tracer.trace is None

        tracer.start_generation(name="gen", input={"q": "hello"})
        assert tracer.generation is None

    @patch("app.core.langfuse.langfuse.Langfuse")
    def test_end_generation_without_generation_is_noop(
        self, mock_langfuse_class: MagicMock, valid_credentials: dict
    ) -> None:
        client, root_span, _ = make_langfuse_mock()
        root_span.start_observation.side_effect = Exception("Generation failed")
        mock_langfuse_class.return_value = client

        tracer = LangfuseTracer(credentials=valid_credentials)
        tracer.start_trace(name="test", input={"q": "hello"})
        tracer.start_generation(name="gen", input={"q": "hello"})  # Fails
        assert tracer.generation is None

        tracer.end_generation(output={"response": "world"})  # No exception
