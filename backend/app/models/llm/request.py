from datetime import datetime
from enum import Enum
from typing import Annotated, Any, Literal, Self, TypeVar, Union
from uuid import UUID, uuid4

import sqlalchemy as sa
from pydantic import (
    ConfigDict,
    Discriminator,
    HttpUrl,
    Tag,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Field, Index, SQLModel, text

from app.core.util import now
from app.models.llm.constants import (
    DEFAULT_ELEVENLABS_STT_MODEL,
    DEFAULT_ELEVENLABS_TTS_MODEL,
    DEFAULT_SARVAM_STT_MODEL,
    DEFAULT_SARVAM_TTS_MODEL,
    DEFAULT_STT_MODEL,
    DEFAULT_TTS_MODEL,
    CompletionType,
    KaapiProvider,
    NativeProvider,
    Provider,
    STTProvider,
    TextProvider,
    TTSProvider,
    normalize_bcp47_language,
)
from app.models.llm.decision import (
    DECISION_IMAGE_MIME_TYPES,
    DECISION_MAX_IMAGE_BYTES,
    DECISION_MAX_IMAGES,
    DECISION_MAX_TEXT_LENGTH,
    DECISION_MAX_TOTAL_IMAGE_BYTES,
    DECISION_URL_SCHEME,
    DecisionLLMParams,
    KaapiDecisionCompletionConfig,
)


class ParamSerialization:
    """Serialize params in the pre-typed wire format: None fields dropped, and
    the defaulted `temperature` dropped when the caller never set it.

    Every dump site (Celery `request_data`, persisted config blobs, responses)
    relies on this — without it, a JSON round-trip bakes `temperature: 0.1`
    into `model_fields_set` and the unset-temperature semantics are lost, so
    providers would receive a temperature the user never asked for.
    """

    @model_serializer(mode="wrap")
    def _dump_compact(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        serialized_params = {k: v for k, v in handler(self).items() if v is not None}
        if "temperature" not in self.model_fields_set:
            serialized_params.pop("temperature", None)
        return serialized_params


class TextLLMParams(ParamSerialization, SQLModel):
    model: str | None = Field(
        default=None,
        description=(
            "Provider model to use. If omitted, the Kaapi mapper falls back to "
            "DEFAULT_TEXT_MODELS for the selected provider."
        ),
    )
    instructions: str | None = Field(
        default=None,
    )
    knowledge_base_ids: list[str] | None = Field(
        default=None,
        description="List of vector store IDs to use for knowledge retrieval",
    )
    reasoning: Literal["low", "medium", "high"] | None = Field(
        default=None,
        description="Reasoning configuration or instructions",
    )
    effort: Literal[
        "none", "minimal", "low", "medium", "high", "xhigh", "max"
    ] | None = Field(
        default=None,
        description="Model-specific reasoning effort setting for reasoning-capable models",
    )
    summary: Literal["auto", "detailed", "concise"] | None = Field(
        default=None,
        description=(
            "Model-specific reasoning summary preference. " "Use null/None to disable."
        ),
    )
    thinking: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Anthropic adaptive-thinking container, forwarded to the provider as-is "
            "(e.g. {'type': 'enabled', 'budget_tokens': 4096})"
        ),
    )
    thinking_level: Literal["minimal", "low", "medium", "high"] | None = Field(
        default=None,
        description="Google thinking level for thinking-capable Gemini models",
    )
    temperature: float | None = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
    )
    top_p: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Nucleus sampling parameter",
    )
    max_output_tokens: int | None = Field(
        default=None,
        ge=1,
        description="Maximum tokens to generate in the response",
    )
    max_num_results: int | None = Field(
        default=None,
        ge=1,
        description="Maximum number of candidate results to return",
    )


class STTLLMParams(ParamSerialization, SQLModel):
    model_config = {"extra": "forbid"}

    model: str = DEFAULT_STT_MODEL
    instructions: str | None = None
    input_language: str | None = "auto"
    output_language: str | None = None
    response_format: Literal["text"] | None = Field(
        None,
        description="Currently supports text type",
    )
    temperature: float | None = Field(
        default=None,
        ge=0.01,  # sarvam minimum 0.01
        le=2.0,
        description="Temperature parameter (not supported by all STT providers)",
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_language_casing(cls, data: object) -> object:
        """Accept a language name, bare ISO code, or BCP-47 tag in any casing
        (e.g. 'hindi' / 'hi' / 'hi-in' -> 'hi-IN') so provider mappers keyed
        on the canonical tag still find a match."""
        if not isinstance(data, dict):
            return data
        for field in ("input_language", "output_language"):
            value = data.get(field)
            if isinstance(value, str):
                data[field] = normalize_bcp47_language(value)
        return data


class TTSLLMParams(ParamSerialization, SQLModel):
    model_config = {"extra": "forbid"}

    model: str = DEFAULT_TTS_MODEL
    # None lets each provider pick its own default speaker; Gemini falls back to DEFAULT_TTS_VOICE.
    voice: str | None = None
    language: str | None = None
    response_format: Literal["mp3", "wav", "ogg"] | None = "wav"
    instructions: str | None = Field(default=None, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def normalize_language_casing(cls, data: object) -> object:
        """Accept a language name, bare ISO code, or BCP-47 tag in any casing
        (e.g. 'hindi' / 'hi' / 'hi-in' -> 'hi-IN') so provider mappers keyed
        on the canonical tag still find a match."""
        if isinstance(data, dict) and isinstance(data.get("language"), str):
            data["language"] = normalize_bcp47_language(data["language"])
        return data

    @model_validator(mode="after")
    def _reject_nonempty_instructions(self) -> Self:
        if self.instructions:
            raise ValueError("instructions is not supported for TTS completions")
        return self


class ProxyLLMParams(SQLModel):
    model_config = {"extra": "forbid"}

    client_llm_url: HttpUrl = Field(
        ...,
        description=(
            "HTTPS URL of the client's own LLM endpoint. Kaapi forwards the "
            "(guardrail-sanitised) input here and applies output guardrails to the response."
        ),
    )

    @model_validator(mode="after")
    def _require_https(self) -> Self:
        if self.client_llm_url.scheme != "https":
            raise ValueError(
                f"client_llm_url must be HTTPS, got scheme: {self.client_llm_url.scheme}"
            )
        return self


KaapiLLMParams = Union[
    TextLLMParams, STTLLMParams, TTSLLMParams, ProxyLLMParams, DecisionLLMParams
]


# Input type models for discriminated union
class TextContent(SQLModel):
    format: Literal["text"] = "text"
    value: str = Field(..., description="Text content")
    language_code: str | None = Field(
        None, description="Optional detected language code in STT 'auto' mode"
    )


class AudioContent(SQLModel):
    format: Literal["base64", "url"] = "base64"
    value: str = Field(
        ..., description="Base64 encoded audio or public URL to download from"
    )
    # keeping the mime_type liberal here, since does not affect base64 encoding
    mime_type: str | None = Field(
        None,
        description="MIME type of the audio (e.g., audio/wav, audio/mp3, audio/ogg)",
    )
    uri: str | None = Field(
        None,
        description="Presigned URL to the audio file in object storage (when available)",
    )


class ImageContent(SQLModel):
    format: Literal["base64", "url"] = "base64"
    value: str = Field(
        ..., description="Base64 encoded image or Public URL to the image"
    )
    # keeping the mime_type
    mime_type: str | None = Field(
        None,
        description="MIME type of the image (e.g., image/png, image/jpeg)",
    )


class PDFContent(SQLModel):
    format: Literal["base64", "url"] = "base64"
    value: str = Field(..., description="Base64 encoded PDF or Public URL to the PDF")
    # keeping the mime_type
    mime_type: str | None = Field(
        None,
        description="MIME type of the PDF (e.g., application/pdf)",
    )


class TextInput(SQLModel):
    type: Literal["text"] = "text"
    content: TextContent


class AudioInput(SQLModel):
    type: Literal["audio"] = "audio"
    content: AudioContent


class ImageInput(SQLModel):
    type: Literal["image"] = "image"
    content: ImageContent | list[ImageContent]


class PDFInput(SQLModel):
    type: Literal["pdf"] = "pdf"
    content: PDFContent | list[PDFContent]


# Discriminated union for query input types
QueryInput = Annotated[
    Union[TextInput, AudioInput, ImageInput, PDFInput],
    Field(discriminator="type"),
]


class ConversationConfig(SQLModel):
    id: str | None = Field(
        default=None,
        description=(
            "Identifier for an existing conversation. "
            "Used to retrieve the previous message context and continue the chat. "
            "If not provided and `auto_create` is True, a new conversation will be created."
        ),
    )
    auto_create: bool = Field(
        default=False,
        description=(
            "Only if True and no `id` is provided, a new conversation will be created automatically."
        ),
    )

    @model_validator(mode="after")
    def validate_conversation_logic(self):
        if self.id and self.auto_create:
            raise ValueError(
                "Cannot specify both 'id' and 'auto_create=True'. "
                "Use 'id' to continue an existing conversation, or set 'auto_create=True' to create a new one."
            )
        return self


# Query Parameters (dynamic per request)
class QueryParams(SQLModel):
    """Query-specific parameters for each LLM call."""

    input: str | QueryInput | list[QueryInput] = Field(
        ...,
        description=(
            "User input - either a plain string (text) or a structured input object. "
        ),
    )
    conversation: ConversationConfig | None = Field(
        default=None,
        description="Conversation control configuration for context handling.",
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_input(cls, data: Any) -> Any:
        """Normalize plain string input to TextInput for consistency."""
        if isinstance(data, dict) and "input" in data:
            input_val = data["input"]
            if isinstance(input_val, str):
                data["input"] = {
                    "type": "text",
                    "content": {"format": "text", "value": input_val},
                }
        return data

    @model_validator(mode="after")
    def validate_input_not_empty(self) -> "QueryParams":
        """Reject inputs that would reach the provider with no content.

        Blank text is checked in execute_llm_call, after prompt_template interpolation.
        """
        inputs = self.input if isinstance(self.input, list) else [self.input]
        if not inputs:
            raise ValueError("Input must contain at least one item.")
        for item in inputs:
            if isinstance(item, TextInput):
                continue
            contents = (
                item.content if isinstance(item.content, list) else [item.content]
            )
            if not contents:
                raise ValueError(f"{item.type} input must contain at least one file.")
            if any(not content.value.strip() for content in contents):
                raise ValueError(f"{item.type} input value must not be empty.")
        # prompt_template is not applied to list input, so blank-only text here stays blank.
        if isinstance(self.input, list) and all(
            isinstance(item, TextInput) and not item.content.value.strip()
            for item in inputs
        ):
            raise ValueError("Text input must not be empty.")
        return self


class NativeCompletionConfig(SQLModel):
    """
    Native provider configuration (pass-through).
    All parameters are forwarded as-is to the provider's API without transformation.
    Supports any LLM provider's native API format.
    """

    provider: NativeProvider = Field(
        ...,
        description="Native provider type (e.g., openai-native)",
    )
    params: dict[str, Any] = Field(
        ...,
        description="Provider-specific parameters (schema varies by provider), should exactly match the provider's endpoint params structure",
    )
    type: CompletionType = Field(
        ..., description="Completion config type. Params schema varies by type"
    )


class KaapiTextCompletionConfig(SQLModel):
    """Kaapi-standardized text completion config (OpenAI/Google/Anthropic)."""

    provider: TextProvider | None = Field(
        default=None,
        description=(
            "LLM provider for text completions (openai, google, anthropic, "
            "google-aistudio, google-gcp). Omit to use the platform default "
            "for the type."
        ),
    )
    type: Literal[CompletionType.TEXT] = Field(
        ..., description="Completion config type. Params schema varies by type"
    )
    params: TextLLMParams = Field(
        ..., description="Kaapi-standardized parameters mapped to provider-specific API"
    )


# The params' default `model` is a Gemini model; other providers need their own.
_NON_GEMINI_DEFAULT_MODELS: dict[tuple[str, CompletionType], str] = {
    (Provider.SARVAMAI, CompletionType.STT): DEFAULT_SARVAM_STT_MODEL,
    (Provider.SARVAMAI, CompletionType.TTS): DEFAULT_SARVAM_TTS_MODEL,
    (Provider.ELEVENLABS, CompletionType.STT): DEFAULT_ELEVENLABS_STT_MODEL,
    (Provider.ELEVENLABS, CompletionType.TTS): DEFAULT_ELEVENLABS_TTS_MODEL,
}


_AudioParamsT = TypeVar("_AudioParamsT", STTLLMParams, TTSLLMParams)


def _with_provider_default_model(
    provider: str | None,
    completion_type: CompletionType,
    params: _AudioParamsT,
) -> _AudioParamsT:
    default_model = _NON_GEMINI_DEFAULT_MODELS.get((provider, completion_type))
    if default_model is None or "model" in params.model_fields_set:
        return params
    return params.model_copy(update={"model": default_model})


class KaapiSTTCompletionConfig(SQLModel):
    """Kaapi-standardized STT completion config (Google/Sarvam/ElevenLabs)."""

    provider: STTProvider | None = Field(
        default=None,
        description=(
            "LLM provider for STT (google, google-aistudio, sarvamai, elevenlabs). "
            "Omit to auto-select the configured Google credential at run time."
        ),
    )
    type: Literal[CompletionType.STT] = Field(
        ..., description="Completion config type. Params schema varies by type"
    )
    params: STTLLMParams = Field(
        ..., description="Kaapi-standardized parameters mapped to provider-specific API"
    )

    @model_validator(mode="after")
    def _default_model_for_provider(self) -> Self:
        self.params = _with_provider_default_model(
            self.provider, CompletionType.STT, self.params
        )
        return self


class KaapiTTSCompletionConfig(SQLModel):
    """Kaapi-standardized TTS completion config (Google/Sarvam/ElevenLabs)."""

    provider: TTSProvider | None = Field(
        default=None,
        description=(
            "LLM provider for TTS (google, google-aistudio, sarvamai, elevenlabs). "
            "Omit to auto-select the configured Google credential at run time."
        ),
    )
    type: Literal[CompletionType.TTS] = Field(
        ..., description="Completion config type. Params schema varies by type"
    )
    params: TTSLLMParams = Field(
        ..., description="Kaapi-standardized parameters mapped to provider-specific API"
    )

    @model_validator(mode="after")
    def _default_model_for_provider(self) -> Self:
        self.params = _with_provider_default_model(
            self.provider, CompletionType.TTS, self.params
        )
        return self


KaapiCompletionConfig = Annotated[
    Union[
        KaapiTextCompletionConfig,
        KaapiSTTCompletionConfig,
        KaapiTTSCompletionConfig,
        KaapiDecisionCompletionConfig,
    ],
    Field(discriminator="type"),
]


_KAAPI_CONFIG_BY_TYPE: dict[CompletionType, type[SQLModel]] = {
    CompletionType.TEXT: KaapiTextCompletionConfig,
    CompletionType.STT: KaapiSTTCompletionConfig,
    CompletionType.TTS: KaapiTTSCompletionConfig,
    CompletionType.DECISION: KaapiDecisionCompletionConfig,
}


def build_kaapi_completion_config(
    *,
    provider: KaapiProvider | str | None,
    type: CompletionType | str,
    params: TextLLMParams
    | STTLLMParams
    | TTSLLMParams
    | DecisionLLMParams
    | dict[str, Any],
) -> (
    KaapiTextCompletionConfig
    | KaapiSTTCompletionConfig
    | KaapiTTSCompletionConfig
    | KaapiDecisionCompletionConfig
):
    """Construct the KaapiCompletionConfig variant matching `type`."""
    config_class = _KAAPI_CONFIG_BY_TYPE[CompletionType(type)]
    return config_class(provider=provider, type=type, params=params)


class ProxyCompletionConfig(SQLModel):
    """
    Proxy completion: Kaapi forwards the (guardrail-sanitised) input to the
    client's own LLM endpoint and applies output guardrails to the response.
    No upstream provider is dispatched — `provider` is fixed to "proxy" so
    the discriminated union can route cleanly.
    """

    provider: Literal["proxy"] = Field(
        "proxy",
        description=(
            "Discriminator value for the proxy variant. Auto-injected when "
            "type=proxy; clients may omit it."
        ),
    )
    type: Literal["proxy"] = Field(..., description="Must be 'proxy'.")
    params: ProxyLLMParams = Field(
        ...,
        description="Proxy params (client_llm_url, ...)",
    )


# Discriminated union for completion configs based on provider field
CompletionConfig = Annotated[
    Union[
        NativeCompletionConfig,
        KaapiTextCompletionConfig,
        KaapiSTTCompletionConfig,
        KaapiTTSCompletionConfig,
        KaapiDecisionCompletionConfig,
        ProxyCompletionConfig,
    ],
    Field(discriminator="provider"),
]


class Validator(SQLModel):
    """Reference to a validator config saved in the guardrails service."""

    validator_config_id: UUID
    is_enabled: bool = Field(
        default=True,
        description="When false, the reference is neither fetched nor run.",
    )


class InlineValidatorTypeEnum(str, Enum):
    """Validator types productised for tenants; mirrors GET /guardrails."""

    CONTENT_SAFETY = "content_safety"
    GENDER_ASSUMPTION_BIAS = "gender_assumption_bias"
    PII_REMOVER = "pii_remover"
    TOPIC_RELEVANCE_LLM = "topic_relevance_llm"
    ULI_SLUR_MATCH = "uli_slur_match"


class InlineValidator(SQLModel):
    """Validator spec stored directly in the config blob.

    Per-type params (on_fail, languages, ban_list_id, ...) are extras validated by the
    guardrails service, so they are allowed through untouched here.
    """

    model_config = ConfigDict(extra="allow")  # pyright: ignore[reportAssignmentType]

    type: InlineValidatorTypeEnum = Field(..., description="Guardrails validator type")
    is_enabled: bool = Field(
        default=True,
        description="When false, the spec is kept in the blob but not run.",
    )


def _guardrail_entry_tag(value: Any) -> str:
    if isinstance(value, dict):
        return "ref" if "validator_config_id" in value else "inline"
    return "ref" if hasattr(value, "validator_config_id") else "inline"


# Explicit tag: InlineValidator allows extras, so a smart union could also
# swallow a reference dict that happens to carry a `type`.
GuardrailEntry = Annotated[
    Annotated[Validator, Tag("ref")] | Annotated[InlineValidator, Tag("inline")],
    Discriminator(_guardrail_entry_tag),
]


class PromptTemplate(SQLModel):
    template: str = Field(..., description="Template string with {{input}} placeholder")


class ConfigBlob(SQLModel):
    """Raw JSON blob of config."""

    completion: CompletionConfig = Field(..., description="Completion configuration")

    @model_validator(mode="before")
    @classmethod
    def _default_proxy_provider(cls, data: Any) -> Any:
        """For `type=proxy`, provider is meaningless to the caller.
        Inject provider="proxy" so the CompletionConfig discriminator routes
        to ProxyCompletionConfig without forcing the client to set it."""
        if not isinstance(data, dict):
            return data
        completion = data.get("completion")
        if (
            isinstance(completion, dict)
            and completion.get("type") == Provider.PROXY.value
        ):
            existing = completion.get("provider")
            if existing in (None, Provider.PROXY.value):
                completion["provider"] = Provider.PROXY.value
        return data

    @model_validator(mode="before")
    @classmethod
    def _validate_decision_completion(cls, data: Any) -> Any:
        """Validate a Decision completion against its own model, so a bad config
        reports the real problem instead of one error per union member."""
        if not isinstance(data, dict):
            return data
        completion = data.get("completion")
        if (
            not isinstance(completion, dict)
            or completion.get("type") != CompletionType.DECISION.value
        ):
            return data
        # Checked here, not on NativeCompletionConfig: the mapper builds a native
        # Decision config internally after the client's config is validated.
        if str(completion.get("provider", "")).endswith("-native"):
            raise ValueError(
                "Decision configs must use a Kaapi provider (openai, google-aistudio or google), not a native one."
            )
        data["completion"] = KaapiDecisionCompletionConfig.model_validate(completion)
        return data

    # used for llm-chain to provide prompt interpolation
    prompt_template: PromptTemplate | None = Field(
        default=None,
        description="Prompt template with {{input}} placeholder to wrap around the user input",
    )

    input_guardrails: list[GuardrailEntry] | None = Field(
        default=None,
        description="Guardrails applied to validate/sanitize the input before the LLM call",
    )

    output_guardrails: list[GuardrailEntry] | None = Field(
        default=None,
        description="Guardrails applied to validate/sanitize the output after the LLM call",
    )
    # Future additions:
    # classifier: ClassifierConfig | None = None
    # pre_filter: PreFilterConfig | None = None

    @model_validator(mode="after")
    def _validate_decision_blob(self) -> Self:
        # Input guardrails are planned for Decision; output guardrails and templates never apply.
        if self.completion.type != CompletionType.DECISION:
            return self
        if self.input_guardrails or self.output_guardrails:
            raise ValueError("Guardrails are not supported on a Decision config.")
        if self.prompt_template is not None:
            raise ValueError("prompt_template is not supported on a Decision config.")
        return self


class LLMCallConfig(SQLModel):
    """
    Complete configuration for LLM call including all processing stages.
    Either references a stored config (id + version) or provides an ad-hoc config blob.
    Depending on which is provided, only one of the two options should be used.
    """

    id: UUID | None = Field(
        default=None,
        description=(
            "Identifier for an existing LLM call configuration. [require version if provided]"
        ),
    )
    version: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Version of the stored config to use. [require if id is provided]"
        ),
    )

    blob: ConfigBlob | None = Field(
        default=None,
        description=(
            "Raw JSON blob of the full configuration. Used for ad-hoc configurations without storing."
            "Either this or (id + version) must be provided."
        ),
    )

    @model_validator(mode="after")
    def validate_config_logic(self):
        has_stored = self.id is not None or self.version is not None
        has_blob = self.blob is not None

        if has_stored and has_blob:
            raise ValueError(
                "Provide either 'id' with 'version' for stored config OR 'blob' for ad-hoc config, not both."
            )

        if has_stored:
            if not self.id or not self.version:
                raise ValueError(
                    "'id' and 'version' must both be provided together for stored config."
                )
            return self

        if not has_blob:
            raise ValueError(
                "Must provide either a stored config (id + version) or an ad-hoc config (blob)."
            )

        return self

    @property
    def is_stored_config(self) -> bool:
        """Check if the config refers to a stored config or not."""
        return self.id is not None and self.version is not None


class LLMCallRequest(SQLModel):
    """
    API request for an LLM completion.

    The `config` field accepts either:
    - **Stored config (id + version)** — recommended for all production use.
    - **Inline config blob** — for testing or validating new configs.

    Prefer stored configs in production; use blobs only for development/testing/validations.
    """

    query: QueryParams = Field(..., description="Query-specific parameters")
    config: LLMCallConfig = Field(
        ...,
        description=(
            "Complete LLM call configuration, provided either by reference (id + version) "
            "or as config blob. Use the blob only for testing/validation; "
            "in production, always use the id + version."
        ),
    )
    callback_url: HttpUrl | None = Field(
        default=None, description="Webhook URL for async response delivery"
    )
    include_provider_raw_response: bool = Field(
        default=False,
        description="Whether to include the raw LLM provider response in the output",
    )
    include_guardrail_metadata: bool = Field(
        default=False,
        description="Include per-validator guardrail metadata (input/output text, pass/fail) in the response",
    )
    request_metadata: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Client-provided metadata passed through unchanged in the response. "
            "Use this to correlate responses with requests or track request state. "
            "The exact dictionary provided here will be returned in the response metadata field."
        ),
    )


DecisionInput = Annotated[Union[TextInput, ImageInput], Field(discriminator="type")]


class DecisionQueryParams(SQLModel):
    """Decision call input: text and images only, no conversation, size-limited."""

    model_config = {"extra": "forbid"}

    input: str | DecisionInput | list[DecisionInput] = Field(
        ..., description="Text, one or more images, or text and images together"
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize_input(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("input"), str):
            data["input"] = {
                "type": "text",
                "content": {"format": "text", "value": data["input"]},
            }
        return data

    @model_validator(mode="after")
    def _check_limits(self) -> Self:
        parts = self.input if isinstance(self.input, list) else [self.input]
        images = [
            image
            for part in parts
            if isinstance(part, ImageInput)
            for image in (
                part.content if isinstance(part.content, list) else [part.content]
            )
        ]
        text_length = sum(
            len(part.content.value) for part in parts if isinstance(part, TextInput)
        )
        if text_length > DECISION_MAX_TEXT_LENGTH:
            raise ValueError(
                f"Text input is longer than {DECISION_MAX_TEXT_LENGTH} characters."
            )
        if len(images) > DECISION_MAX_IMAGES:
            raise ValueError(f"At most {DECISION_MAX_IMAGES} images per request.")

        total_bytes = 0
        for image in images:
            if image.mime_type not in DECISION_IMAGE_MIME_TYPES:
                raise ValueError(
                    f"Image mime_type must be one of {', '.join(DECISION_IMAGE_MIME_TYPES)}."
                )
            if image.format == "url":
                if not image.value.startswith(DECISION_URL_SCHEME):
                    raise ValueError("Image URLs must use https.")
                continue
            # Each 4 base64 chars decode to 3 bytes; trailing '=' padding is not data.
            size = len(image.value) * 3 // 4 - image.value[-2:].count("=")
            if size > DECISION_MAX_IMAGE_BYTES:
                raise ValueError(
                    f"A base64 image is larger than {DECISION_MAX_IMAGE_BYTES // (1024 * 1024)} MB."
                )
            total_bytes += size
        if total_bytes > DECISION_MAX_TOTAL_IMAGE_BYTES:
            raise ValueError(
                f"Base64 images exceed {DECISION_MAX_TOTAL_IMAGE_BYTES // (1024 * 1024)} MB in total; send URLs instead."
            )
        return self


class DecisionCallRequest(SQLModel):
    """API request for POST /decisions/call; the job runs it as an LLMCallRequest."""

    query: DecisionQueryParams = Field(..., description="Decision input")
    config: LLMCallConfig = Field(
        ...,
        description="A Decision config, by reference (id + version) or as a config blob",
    )
    callback_url: HttpUrl | None = Field(
        default=None, description="Webhook URL for async response delivery"
    )
    request_metadata: dict[str, Any] | None = Field(
        default=None,
        description="Client metadata, returned in the webhook and poll response metadata",
    )


class LlmCall(SQLModel, table=True):
    """
    Database model for tracking LLM API call requests and responses.

    Stores both request inputs and response outputs for traceability,
    supporting multimodal inputs (text, audio, image) and various completion types.
    """

    __tablename__ = "llm_call"
    __table_args__ = (
        Index(
            "idx_llm_call_job_id",
            "job_id",
            postgresql_where=text("deleted_at IS NULL"),
        ),
        Index(
            "idx_llm_call_conversation_id",
            "conversation_id",
            postgresql_where=text("conversation_id IS NOT NULL AND deleted_at IS NULL"),
        ),
        Index(
            "idx_llm_call_chain_id",
            "chain_id",
            postgresql_where=text("chain_id IS NOT NULL"),
        ),
    )

    id: UUID = Field(
        default_factory=uuid4,
        primary_key=True,
        sa_column_kwargs={"comment": "Unique identifier for the LLM call record"},
    )

    job_id: UUID = Field(
        foreign_key="job.id",
        nullable=False,
        ondelete="CASCADE",
        sa_column_kwargs={
            "comment": "Reference to the parent job (status tracked in job table)"
        },
    )

    project_id: int = Field(
        foreign_key="project.id",
        nullable=False,
        ondelete="CASCADE",
        sa_column_kwargs={
            "comment": "Reference to the project this LLM call belongs to"
        },
    )

    organization_id: int = Field(
        foreign_key="organization.id",
        nullable=False,
        ondelete="CASCADE",
        sa_column_kwargs={
            "comment": "Reference to the organization this LLM call belongs to"
        },
    )

    chain_id: UUID | None = Field(
        default=None,
        foreign_key="llm_chain.id",
        nullable=True,
        ondelete="SET NULL",
        sa_column_kwargs={
            "comment": "Reference to the parent chain (NULL for standalone llm_call requests)"
        },
    )

    # Request fields
    input: str = Field(
        ...,
        sa_column_kwargs={
            "comment": "User input - text string, binary data, or file path for multimodal"
        },
    )

    # NOTE: image, pdf, multimodal are internal labels stored in the table not user facing.
    input_type: Literal["text", "audio", "image", "pdf", "multimodal"] = Field(
        ...,
        sa_column=sa.Column(
            sa.String,
            nullable=False,
            comment="Input type: text, audio, image, pdf, multimodal",
        ),
    )

    output_type: Literal["text", "audio", "image", "decision"] | None = Field(
        default=None,
        sa_column=sa.Column(
            sa.String,
            nullable=True,
            comment="Expected output type: text, audio, image",
        ),
    )

    # Provider and model info
    provider: str = Field(
        ...,
        sa_column=sa.Column(
            sa.String,
            nullable=False,
            comment="AI provider as sent by user (e.g openai, -native, google)",
        ),
    )

    model: str = Field(
        ...,
        sa_column_kwargs={
            "comment": "Specific model used e.g. 'gpt-4o', 'gemini-2.5-pro'"
        },
    )

    # Response fields
    provider_response_id: str | None = Field(
        default=None,
        sa_column_kwargs={
            "comment": "Original response ID from the provider (e.g., OpenAI's response ID)"
        },
    )

    content: dict[str, Any] | None = Field(
        default=None,
        sa_column=sa.Column(
            JSONB,
            nullable=True,
            comment="Response content: {text: '...'}, {audio_bytes: '...'}, or {image: '...'}",
        ),
    )

    usage: dict[str, Any] | None = Field(
        default=None,
        sa_column=sa.Column(
            JSONB,
            nullable=True,
            comment="Token usage: {input_tokens, output_tokens, reasoning_tokens}",
        ),
    )

    # Conversation tracking
    conversation_id: str | None = Field(
        default=None,
        sa_column_kwargs={
            "comment": "Identifier linking this response to its conversation thread"
        },
    )

    auto_create: bool | None = Field(
        default=None,
        sa_column_kwargs={
            "comment": "Whether to auto-create conversation if conversation_id doesn't exist (OpenAI specific)"
        },
    )

    # Configuration - stores either {config_id, config_version} or {config_blob}
    config: dict[str, Any] | None = Field(
        default=None,
        sa_column=sa.Column(
            JSONB,
            nullable=True,
            comment="Configuration: {config_id, config_version} for stored config OR {config_blob} for ad-hoc config",
        ),
    )

    metadata_: dict[str, Any] | None = Field(
        default=None,
        sa_column=sa.Column(
            "metadata",
            JSONB,
            nullable=True,
            comment="Future-proof extensibility catch-all (e.g. guardrail results)",
        ),
    )

    # Timestamps
    inserted_at: datetime = Field(
        default_factory=now,
        nullable=False,
        sa_column_kwargs={"comment": "Timestamp when the LLM call was created"},
    )

    updated_at: datetime = Field(
        default_factory=now,
        sa_column=sa.Column(
            sa.DateTime,
            default=now,
            nullable=False,
            onupdate=now,
            comment="Timestamp when the LLM call was last updated",
        ),
    )

    deleted_at: datetime | None = Field(
        default=None,
        nullable=True,
        sa_column_kwargs={"comment": "Timestamp when the record was soft-deleted"},
    )


class ChainBlock(SQLModel):
    """A single block in an LLM chain execution."""

    config: LLMCallConfig = Field(
        ..., description="LLM call configuration (stored id+version OR ad-hoc blob)"
    )

    include_provider_raw_response: bool = Field(
        default=False,
        description="Whether to include the raw LLM provider response in the output for this block",
    )

    intermediate_callback: bool = Field(
        default=False,
        description="Whether to send intermediate callback after this block completes",
    )

    conversation: ConversationConfig | None = Field(
        default=None,
        description=(
            "Conversation for this block's LLM call. Blocks after the first get "
            "a fresh query built from the previous output, so this is how a later "
            "block continues a conversation."
        ),
    )

    reply_language: str | None = Field(
        default=None,
        description=(
            "Language the reply should be in (BCP-47, e.g. hi-IN). On a text block, "
            "an instruction to reply in this language is appended; on a TTS block, "
            "it is used as `language` when none is set. Ignored on other blocks."
        ),
    )

    @field_validator("reply_language")
    @classmethod
    def _normalize_reply_language(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = normalize_bcp47_language(value)
        return None if normalized in ("auto", "unknown") else normalized


class LLMChainRequest(SQLModel):
    """
    API request for an LLM chain execution.

    Orchestrates multiple LLM calls sequentially where each block's output
    becomes the next block's input.
    """

    query: QueryParams = Field(
        ..., description="Initial query input for the first block in the chain"
    )

    blocks: list[ChainBlock] = Field(
        ..., min_length=1, description="Ordered list of blocks to execute sequentially"
    )

    callback_url: HttpUrl | None = Field(
        default=None, description="Webhook URL for async response delivery"
    )

    request_metadata: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Client-provided metadata passed through unchanged in the response. "
            "Use this to correlate responses with requests or track request state. "
            "The exact dictionary provided here will be returned in the response metadata field."
        ),
    )


class ChainStatus(str, Enum):
    """Status of an LLM chain execution."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    FAILED = "FAILED"
    COMPLETED = "COMPLETED"


class LlmChain(SQLModel, table=True):
    """
    Database model for tracking LLM chain execution

    it manages and orchestrates sequential llm_call executions.
    """

    __tablename__ = "llm_chain"
    __table_args__ = (
        Index(
            "idx_llm_chain_job_id",
            "job_id",
        ),
    )

    id: UUID = Field(
        default_factory=uuid4,
        primary_key=True,
        sa_column_kwargs={"comment": "Unique identifier for the LLM chain record"},
    )

    job_id: UUID = Field(
        foreign_key="job.id",
        nullable=False,
        ondelete="CASCADE",
        sa_column_kwargs={
            "comment": "Reference to the parent job (status tracked in job table)"
        },
    )

    project_id: int = Field(
        foreign_key="project.id",
        nullable=False,
        ondelete="CASCADE",
        sa_column_kwargs={
            "comment": "Reference to the project this LLM call belongs to"
        },
    )

    organization_id: int = Field(
        foreign_key="organization.id",
        nullable=False,
        ondelete="CASCADE",
        sa_column_kwargs={
            "comment": "Reference to the organization this LLM call belongs to"
        },
    )

    status: ChainStatus = Field(
        default=ChainStatus.PENDING,
        sa_column_kwargs={
            "comment": "Chain execution status (pending, running, failed, completed)"
        },
    )

    error: str | None = Field(
        default=None,
        nullable=True,
        sa_column_kwargs={"comment": "Error message if the chain execution failed"},
    )

    block_sequences: list[str] | None = Field(
        default_factory=list,
        sa_column=sa.Column(
            JSONB,
            nullable=True,
            comment="Ordered list of llm_call UUIDs as blocks complete",
        ),
    )

    total_blocks: int = Field(
        ..., sa_column_kwargs={"comment": "Total number of blocks to execute"}
    )

    number_of_blocks_processed: int = Field(
        default=0,
        sa_column_kwargs={
            "comment": "Number of blocks processed so far (used for tracking progress)"
        },
    )

    # Request fields
    input: str = Field(
        ...,
        sa_column_kwargs={
            "comment": "First block user's input - text string, binary data, or file path for multimodal"
        },
    )

    output: dict[str, Any] | None = Field(
        default=None,
        sa_column=sa.Column(
            JSONB,
            nullable=True,
            comment="Last block's final output (set on chain completion)",
        ),
    )

    configs: list[dict[str, Any]] | None = Field(
        default=None,
        sa_column=sa.Column(
            JSONB,
            nullable=True,
            comment="Ordered list of block configs as submitted in the request",
        ),
    )

    total_usage: dict[str, Any] | None = Field(
        default=None,
        sa_column=sa.Column(
            JSONB,
            nullable=True,
            comment="Aggregated token usage: {input_tokens, output_tokens, total_tokens}",
        ),
    )

    metadata_: dict[str, Any] | None = Field(
        default=None,
        sa_column=sa.Column(
            "metadata",
            JSONB,
            nullable=True,
            comment="Future-proof extensibility catch-all",
        ),
    )

    inserted_at: datetime = Field(
        default_factory=now,
        nullable=False,
        sa_column_kwargs={"comment": "Timestamp when the chain record was created"},
    )

    updated_at: datetime = Field(
        default_factory=now,
        nullable=False,
        sa_column_kwargs={
            "comment": "Timestamp when the chain record was last updated"
        },
    )
