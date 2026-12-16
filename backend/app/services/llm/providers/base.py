"""Base provider interface for LLM providers.

This module defines the abstract base class that all LLM providers must implement.
It provides a provider-agnostic interface for executing LLM calls.
"""

from abc import ABC, abstractmethod
from typing import Any

from pydantic import model_validator
from sqlmodel import SQLModel

from app.core.audio_utils import AudioRef
from app.models.llm import NativeCompletionConfig, LLMCallResponse, QueryParams
from app.models.llm.request import TextContent, ImageContent, PDFContent

ContentPart = TextContent | ImageContent | PDFContent


class TransientProviderError(str):
    """Provider error text for a failure that a retry can fix; still a plain `str`."""


class MultiModalInput(SQLModel):
    """Resolved multimodal input containing a list of content parts."""

    parts: list[ContentPart]

    @model_validator(mode="after")
    def validate_parts(self):
        if not self.parts:
            raise ValueError("MultiModalInput requires at least one content part")
        return self


class BaseProvider(ABC):
    """Abstract base class for LLM providers.

    All provider implementations (OpenAI, Anthropic, etc.) must inherit from
    this class and implement the required methods.

    Providers directly pass user configuration to their respective APIs.
    User is responsible for providing valid provider-specific parameters.

    Attributes:
        client: The provider-specific client instance
    """

    def __init__(self, client: Any):
        """Initialize provider with client.

        Args:
            client: Provider-specific client instance
        """
        self.client = client

    @staticmethod
    @abstractmethod
    def create_client(credentials: dict[str, Any]) -> Any:
        """
        Static method to instantiate a client instance of the provider
        """
        raise NotImplementedError("Providers must implement create_client method")

    @abstractmethod
    def execute(
        self,
        completion_config: NativeCompletionConfig,
        query: QueryParams,
        resolved_input: str | AudioRef | list[ContentPart] | MultiModalInput,
        include_provider_raw_response: bool = False,
    ) -> tuple[LLMCallResponse | None, str | None]:
        """Execute LLM API call.

        Directly passes the user's config params to provider API along with input.

        Args:
            completion_config: LLM completion configuration, pass params as-is to provider API
            query: Query parameters including input and conversation_id
            resolved_input: Resolved input — string for text/TTS, ``AudioRef`` for STT,
                content list for image/pdf, ``MultiModalInput`` for multi-part requests.
            include_provider_raw_response: Whether to include the raw LLM provider response in the output

        Returns:
            Tuple of (response, error_message)
            - If successful: (LLMCallResponse, None)
            - If failed: (None, error_message)
        """
        raise NotImplementedError("Providers must implement execute method")

    def get_provider_name(self) -> str:
        """Get the name of the provider.

        Returns:
            Provider name (e.g., "openai", "anthropic", "google")
        """
        return self.__class__.__name__.replace("Provider", "").lower()
