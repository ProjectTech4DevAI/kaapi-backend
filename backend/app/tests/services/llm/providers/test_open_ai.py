"""
Tests for the OpenAI provider.
"""

import pytest
from unittest.mock import MagicMock

import openai

from app.models.llm import (
    ImageContent,
    NativeCompletionConfig,
    QueryParams,
)
from app.models.llm.constants import CompletionType
from app.models.llm.request import ConversationConfig

from app.services.llm.providers.base import TransientProviderError
from app.services.llm.providers.open_ai import OpenAIProvider
from app.tests.utils.openai import mock_openai_response
from app.tests.utils.test_data import OPENAI_DEFAULT_MODEL


def _status_error(
    cls: type[openai.APIStatusError], status: int
) -> openai.APIStatusError:
    return cls(
        message="upstream error",
        response=MagicMock(status_code=status, request=MagicMock(), headers={}),
        body=None,
    )


class TestOpenAIProvider:
    """Test cases for the OpenAIProvider class."""

    @pytest.fixture
    def mock_client(self):
        """Create a mock OpenAI client."""
        return MagicMock()

    @pytest.fixture
    def provider(self, mock_client):
        """Create an OpenAIProvider instance with mock client."""
        return OpenAIProvider(client=mock_client)

    @pytest.fixture
    def completion_config(self):
        """Create a basic completion config."""
        return NativeCompletionConfig(
            provider="openai-native",
            type=CompletionType.TEXT,
            params={"model": "gpt-4"},
        )

    @pytest.fixture
    def query_params(self):
        """Create basic query parameters."""
        return QueryParams(input="Test query")

    def test_provider_initialization(self, mock_client):
        """Test OpenAIProvider initializes correctly."""
        provider = OpenAIProvider(client=mock_client)
        assert provider.client == mock_client

    def test_execute_success_without_conversation(
        self, provider, mock_client, completion_config, query_params
    ):
        """Test successful execution without conversation handling."""
        mock_response = mock_openai_response(text="Test response", model="gpt-4")
        mock_client.responses.create.return_value = mock_response

        result, error = provider.execute(completion_config, query_params, "Test query")

        assert error is None
        assert result is not None
        assert result.response.output.content.value == mock_response.output_text
        assert result.response.model == mock_response.model
        assert result.response.provider == "openai-native"
        assert result.response.conversation_id is None
        assert result.usage.input_tokens == mock_response.usage.input_tokens
        assert result.usage.output_tokens == mock_response.usage.output_tokens
        assert result.usage.total_tokens == mock_response.usage.total_tokens
        assert result.provider_raw_response is None

        mock_client.responses.create.assert_called_once()

    def test_execute_with_existing_conversation_id(
        self, provider, mock_client, completion_config, query_params
    ):
        """Test execution with existing conversation ID."""
        conversation_id = "conv_123"
        query_params.conversation = ConversationConfig(id=conversation_id)

        mock_response = mock_openai_response(
            text="Response with conversation",
            model="gpt-4",
            conversation_id=conversation_id,
        )
        mock_client.responses.create.return_value = mock_response

        result, error = provider.execute(completion_config, query_params, "Test query")

        assert error is None
        assert result is not None
        assert result.response.conversation_id == conversation_id

        # Verify conversation ID was passed
        call_args = mock_client.responses.create.call_args
        assert call_args[1]["conversation"] == {"id": conversation_id}

    def test_execute_with_auto_create_conversation(
        self,
        provider,
        mock_client,
        completion_config,
        query_params,
    ):
        """Test execution with auto-create conversation."""
        new_conversation_id = "conv_auto_456"
        query_params.conversation = ConversationConfig(auto_create=True)

        mock_conversation = MagicMock()
        mock_conversation.id = new_conversation_id
        mock_client.conversations.create.return_value = mock_conversation

        mock_response = mock_openai_response(
            text="Response with auto-created conversation",
            model="gpt-4",
            conversation_id=new_conversation_id,
        )
        mock_client.responses.create.return_value = mock_response

        result, error = provider.execute(completion_config, query_params, "Test query")

        assert error is None
        assert result is not None
        assert result.response.conversation_id == new_conversation_id

        mock_client.conversations.create.assert_called_once()

        call_args = mock_client.responses.create.call_args
        assert call_args[1]["conversation"] == {"id": new_conversation_id}

    def test_execute_with_include_provider_raw_response(
        self, provider, mock_client, completion_config, query_params
    ):
        """Test execution with include_provider_raw_response=True."""
        mock_response = mock_openai_response(
            text="Test response",
            model="gpt-4",
            conversation_id="conv_789",
        )
        mock_client.responses.create.return_value = mock_response

        result, error = provider.execute(
            completion_config,
            query_params,
            "Test query",
            include_provider_raw_response=True,
        )

        assert error is None
        assert result is not None
        assert result.provider_raw_response is not None
        assert isinstance(result.provider_raw_response, dict)
        assert result.provider_raw_response == mock_response.model_dump()

    def test_execute_with_type_error(
        self, provider, mock_client, completion_config, query_params
    ):
        """Test handling of TypeError (invalid parameters)."""
        mock_client.responses.create.side_effect = TypeError(
            "unexpected keyword argument 'invalid_param'"
        )

        result, error = provider.execute(completion_config, query_params, "Test query")

        assert result is None
        assert error is not None
        assert "Invalid or unexpected parameter in Config" in error
        assert "unexpected keyword argument" in error

    def test_execute_with_openai_api_error(
        self, provider, mock_client, completion_config, query_params
    ):
        """Generic `openai.APIError` (no specific subclass) falls through to the
        `except openai.OpenAIError` block, which prefixes with "OpenAI error:"
        and uses the raw exception string. No wrapper helper is invoked."""
        mock_client.responses.create.side_effect = openai.APIError(
            message="API request failed",
            request=MagicMock(),
            body=None,
        )

        result, error = provider.execute(completion_config, query_params, "Test query")

        assert result is None
        assert error is not None
        assert error.startswith("OpenAI error:")
        assert "API request failed" in error

    def test_execute_with_generic_exception(
        self, provider, mock_client, completion_config, query_params
    ):
        """Non-OpenAI exceptions land in the `except Exception` catch-all,
        prefixed with "Unexpected error:" and carrying the exception text."""
        mock_client.responses.create.side_effect = Exception("Timeout occurred")

        result, error = provider.execute(completion_config, query_params, "Test query")

        assert result is None
        assert error is not None
        assert error.startswith("Unexpected error:")
        assert "Timeout occurred" in error

    @pytest.mark.parametrize(
        "exception_factory, expected_prefix, expected_status, original_message",
        [
            (
                lambda: openai.RateLimitError(
                    message="quota exceeded",
                    response=MagicMock(
                        status_code=429, request=MagicMock(), headers={}
                    ),
                    body=None,
                ),
                "OpenAI rate limit exceeded",
                429,
                "quota exceeded",
            ),
            (
                lambda: openai.AuthenticationError(
                    message="bad api key",
                    response=MagicMock(
                        status_code=401, request=MagicMock(), headers={}
                    ),
                    body=None,
                ),
                "OpenAI authentication failed",
                401,
                "bad api key",
            ),
            (
                lambda: openai.NotFoundError(
                    message="model not found",
                    response=MagicMock(
                        status_code=404, request=MagicMock(), headers={}
                    ),
                    body=None,
                ),
                "OpenAI resource not found",
                404,
                "model not found",
            ),
            (
                lambda: openai.BadRequestError(
                    message="invalid model param",
                    response=MagicMock(
                        status_code=400, request=MagicMock(), headers={}
                    ),
                    body=None,
                ),
                "OpenAI bad request",
                400,
                "invalid model param",
            ),
            (
                lambda: openai.UnprocessableEntityError(
                    message="cannot process",
                    response=MagicMock(
                        status_code=422, request=MagicMock(), headers={}
                    ),
                    body=None,
                ),
                "OpenAI unprocessable entity",
                422,
                "cannot process",
            ),
            (
                lambda: openai.InternalServerError(
                    message="upstream boom",
                    response=MagicMock(
                        status_code=500, request=MagicMock(), headers={}
                    ),
                    body=None,
                ),
                "OpenAI server error",
                500,
                "upstream boom",
            ),
        ],
    )
    def test_execute_specific_openai_exceptions_use_category_prefix(
        self,
        provider,
        mock_client,
        completion_config,
        query_params,
        exception_factory,
        expected_prefix,
        expected_status,
        original_message,
    ):
        """Each specific OpenAI exception with a dedicated handler emits a
        category-prefixed message including the upstream status code and the
        original error text. Structural assertions only — the remediation
        suffix can evolve without breaking the suite.
        """
        mock_client.responses.create.side_effect = exception_factory()

        result, error = provider.execute(completion_config, query_params, "Test query")

        assert result is None
        assert error is not None
        assert error.startswith(expected_prefix), error
        assert f"code: {expected_status}" in error, error
        assert original_message in error, error

    def test_execute_with_api_timeout_error(
        self, provider, mock_client, completion_config, query_params
    ):
        """APITimeoutError doesn't expose .message — handler interpolates str(e)."""
        mock_client.responses.create.side_effect = openai.APITimeoutError(
            request=MagicMock()
        )

        result, error = provider.execute(completion_config, query_params, "Test query")

        assert result is None
        assert error is not None
        assert error.startswith("OpenAI request timed out:")

    @pytest.mark.parametrize(
        ("exception_factory", "transient"),
        [
            (lambda: _status_error(openai.RateLimitError, 429), True),
            (lambda: _status_error(openai.InternalServerError, 503), True),
            (lambda: _status_error(openai.ConflictError, 409), True),
            (lambda: openai.APITimeoutError(request=MagicMock()), True),
            (lambda: openai.APIConnectionError(request=MagicMock()), True),
            (lambda: _status_error(openai.BadRequestError, 400), False),
            (lambda: _status_error(openai.AuthenticationError, 401), False),
            (lambda: _status_error(openai.PermissionDeniedError, 403), False),
            (lambda: _status_error(openai.NotFoundError, 404), False),
            (lambda: Exception("boom"), False),
        ],
        ids=[
            "429",
            "503",
            "409",
            "timeout",
            "connection",
            "400",
            "401",
            "403",
            "404",
            "unexpected",
        ],
    )
    def test_only_transient_failures_are_marked(
        self,
        provider,
        mock_client,
        completion_config,
        query_params,
        exception_factory,
        transient,
    ):
        mock_client.responses.create.side_effect = exception_factory()

        _, error = provider.execute(completion_config, query_params, "Test query")

        assert isinstance(error, TransientProviderError) is transient

    def test_execute_with_conversation_config_without_id_or_auto_create(
        self, provider, mock_client, completion_config, query_params
    ):
        """Test that conversation is not passed if config exists but has no id or auto_create."""
        query_params.conversation = ConversationConfig()

        mock_response = mock_openai_response(text="Test response", model="gpt-4")
        mock_client.responses.create.return_value = mock_response

        result, error = provider.execute(completion_config, query_params, "Test query")

        assert error is None
        assert result is not None

        call_args = mock_client.responses.create.call_args
        assert "conversation" not in call_args[1]

    def test_execute_merges_params_correctly(
        self, provider, mock_client, completion_config, query_params
    ):
        """Test that completion config params are merged correctly with input."""
        completion_config.params["temperature"] = 0.7
        completion_config.params["max_tokens"] = 100

        mock_response = mock_openai_response(text="Test response", model="gpt-4")
        mock_client.responses.create.return_value = mock_response

        result, error = provider.execute(completion_config, query_params, "Test query")

        assert error is None
        assert result is not None

        # Verify params were merged
        call_args = mock_client.responses.create.call_args
        assert call_args[1]["model"] == "gpt-4"
        assert call_args[1]["temperature"] == 0.7
        assert call_args[1]["max_tokens"] == 100
        assert call_args[1]["input"] == "Test query"

    def test_execute_with_conversation_parameter_removed_when_no_config(
        self, provider, mock_client, query_params
    ):
        """Test that conversation param is removed if it exists in config but no conversation config."""
        # Create a config with conversation in params (should be removed)
        completion_config = NativeCompletionConfig(
            provider="openai-native",
            type=CompletionType.TEXT,
            params={"model": "gpt-4", "conversation": {"id": "old_conv"}},
        )

        mock_response = mock_openai_response(text="Test response", model="gpt-4")
        mock_client.responses.create.return_value = mock_response

        result, error = provider.execute(completion_config, query_params, "Test query")

        assert error is None
        assert result is not None

        # Verify old conversation was removed
        call_args = mock_client.responses.create.call_args
        assert "conversation" not in call_args[1]


DECISION_PHOTO_URL = "https://example.com/media/classroom-photo.jpg"


class TestOpenAIDecision:
    @pytest.fixture
    def mock_client(self):
        return MagicMock()

    @pytest.fixture
    def provider(self, mock_client):
        return OpenAIProvider(client=mock_client)

    @pytest.fixture
    def decision_config(self):
        return NativeCompletionConfig(
            provider="openai-native",
            type=CompletionType.DECISION,
            params={
                "model": OPENAI_DEFAULT_MODEL,
                "decision_type": "classification",
                "questions": [
                    {
                        "type": "choice",
                        "name": "decision",
                        "instructions": "Which label fits?",
                        "choices": [
                            {"value": "watching video", "description": "Screen."},
                            {"value": "students working", "description": "Task."},
                        ],
                    }
                ],
            },
        )

    @pytest.fixture
    def photo_input(self):
        return [
            ImageContent(format="url", value=DECISION_PHOTO_URL, mime_type="image/jpeg")
        ]

    def _answer(self, **answer):
        return {
            "model": "gpt-6-luna-2026-10-01",
            "answers": [{"type": "choice", **answer}],
            "usage": {"input_tokens": 2038, "output_tokens": 0, "total_tokens": 2038},
        }

    def test_decision_is_parsed(
        self, provider, mock_client, decision_config, photo_input
    ):
        mock_client.post.return_value = self._answer(
            choice="watching video",
            confidence=0.97,
            probabilities=[
                {"value": "watching video", "probability": 0.97},
                {"value": "students working", "probability": 0.03},
            ],
        )

        result, error = provider.execute(
            decision_config, QueryParams(input="photo"), photo_input
        )

        assert error is None
        response = result.response
        assert response.provider == "openai"
        assert response.model == "gpt-6-luna-2026-10-01"
        assert response.output.type == "decision"
        assert response.output.content.decision_type == "classification"
        assert response.output.content.choice == "watching video"
        assert response.output.content.confidence == 0.97
        assert response.output.content.probabilities == {
            "watching video": 0.97,
            "students working": 0.03,
        }
        assert result.usage.input_tokens == 2038

    def test_request_body_sends_questions_and_image_with_auto_detail(
        self, provider, mock_client, decision_config, photo_input
    ):
        mock_client.post.return_value = self._answer(choice="watching video")

        provider.execute(decision_config, QueryParams(input="photo"), photo_input)

        path = mock_client.post.call_args.args[0]
        body = mock_client.post.call_args.kwargs["body"]
        assert path == "/decisions"
        assert body["model"] == OPENAI_DEFAULT_MODEL
        assert "decision_type" not in body
        assert body["questions"] == decision_config.params["questions"]
        assert body["input"] == [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": DECISION_PHOTO_URL,
                        "detail": "auto",
                    }
                ],
            }
        ]

    def test_refusal_fails_the_call(
        self, provider, mock_client, decision_config, photo_input
    ):
        mock_client.post.return_value = self._answer()
        mock_client.post.return_value["answers"][0]["type"] = "refusal"

        result, error = provider.execute(
            decision_config, QueryParams(input="photo"), photo_input
        )

        assert result is None
        assert "refused" in error

    def test_unknown_model_returns_the_provider_error(
        self, provider, mock_client, decision_config, photo_input
    ):
        mock_client.post.side_effect = openai.NotFoundError(
            message="The model `gpt-0` does not exist",
            response=MagicMock(status_code=404, request=MagicMock(), headers={}),
            body=None,
        )

        result, error = provider.execute(
            decision_config, QueryParams(input="photo"), photo_input
        )

        assert result is None
        assert error.startswith("OpenAI resource not found")
        assert "gpt-0" in error
