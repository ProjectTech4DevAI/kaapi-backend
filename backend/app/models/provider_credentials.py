from dataclasses import dataclass, field
from enum import Enum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator

# location becomes part of the Vertex hostname, so only a bare region name is allowed.
GCP_LOCATION_PATTERN = r"^[a-z0-9-]+$"


class Provider(str, Enum):
    """Enumeration of supported credential providers."""

    OPENAI = "openai"
    LANGFUSE = "langfuse"
    GOOGLE_AISTUDIO = "google-aistudio"
    GOOGLE_GCP = "google-gcp"
    SARVAMAI = "sarvamai"
    ELEVENLABS = "elevenlabs"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    WEBHOOK_SECRET = "webhook_secret"
    PROXY = "proxy"


CredentialPayload = dict[str, JsonValue]


class ProviderCredentialsBase(BaseModel):
    """Base for provider credential payloads."""

    model_config = ConfigDict(extra="allow")


class OpenAICredentials(ProviderCredentialsBase):
    api_key: str = Field(description="OpenAI API key")


class LangfuseCredentials(ProviderCredentialsBase):
    secret_key: str = Field(description="Langfuse secret key")
    public_key: str = Field(description="Langfuse public key")
    host: str = Field(description="Langfuse host URL")


class GoogleAIStudioCredentials(ProviderCredentialsBase):
    api_key: str = Field(description="Google AI Studio API key")


class SarvamAICredentials(ProviderCredentialsBase):
    api_key: str = Field(description="SarvamAI API key")


class ElevenLabsCredentials(ProviderCredentialsBase):
    api_key: str = Field(description="ElevenLabs API key")


class AnthropicCredentials(ProviderCredentialsBase):
    api_key: str = Field(description="Anthropic API key")


class GoogleCredentials(ProviderCredentialsBase):
    api_key: str = Field(description="Google API key")


class GoogleGcpCredentials(ProviderCredentialsBase):
    sa_key: dict[str, JsonValue] = Field(
        min_length=1, description="Service account key JSON object"
    )
    project_id: str | None = Field(
        default=None,
        description="GCP project ID billed for usage; defaults to sa_key's project",
    )
    location: str = Field(
        default="global",
        pattern=GCP_LOCATION_PATTERN,
        description="GCP region/location",
    )
    gcs_bucket: str | None = Field(
        default=None, description="GCS bucket for STT audio staging and batch jobs"
    )

    @field_validator("location", mode="before")
    @classmethod
    def _blank_location_is_global(cls, value: object) -> object:
        """A blank location means the default, as resolve_gcp_credentials reads it."""
        return value or cls.model_fields["location"].default


class WebhookSecretCredentials(ProviderCredentialsBase):
    webhook_secret: str = Field(
        description="Shared secret used to HMAC-sign outgoing webhooks"
    )


class ProxyCredentials(ProviderCredentialsBase):
    api_key: str = Field(description="Proxy API key")


ProviderCredentials = Annotated[
    OpenAICredentials
    | LangfuseCredentials
    | GoogleAIStudioCredentials
    | SarvamAICredentials
    | ElevenLabsCredentials
    | AnthropicCredentials
    | GoogleCredentials
    | GoogleGcpCredentials
    | WebhookSecretCredentials
    | ProxyCredentials,
    Field(
        description=(
            "Credential payload. The accepted shape depends on the provider it "
            "is keyed by — see the per-provider schemas."
        )
    ),
]


@dataclass
class ProviderConfig:
    """Configuration for a provider: its credential schema and which of those
    fields are secret."""

    model: type[ProviderCredentialsBase]
    sensitive_fields: list[str] = field(default_factory=list)

    @property
    def required_fields(self) -> list[str]:
        """Credential keys the provider cannot be used without, derived from
        the schema so the two can never drift."""
        return [
            name
            for name, model_field in self.model.model_fields.items()
            if model_field.is_required()
        ]
