import base64
import json
import logging
import uuid
from typing import Any, NotRequired, TypedDict, cast

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

# Interactions raises its own error hierarchy, not google.genai.errors; in
# google-genai 2.29 this private module is the only path that exports it.
from google.genai._gaos.lib import compat_errors as interactions_errors
from google.genai.interactions import Interaction

from app.core.audio_utils import (
    AudioRef,
    convert_pcm_to_mp3,
    convert_pcm_to_ogg,
    pcm_to_wav,
    strip_wav_header,
)
from app.models.llm import (
    DecisionCallResponse,
    DecisionLLMResponse,
    ImageContent,
    LLMCallResponse,
    LLMResponse,
    NativeCompletionConfig,
    PDFContent,
    QueryParams,
    TextContent,
    TextOutput,
    Usage,
)
from app.models.llm.constants import (
    DEFAULT_STT_MODEL,
    DEFAULT_TEXT_MODELS,
    DEFAULT_TTS_MODEL,
    DEFAULT_TTS_VOICE,
    CompletionType,
)
from app.crud.model_config import NATIVE_PROVIDER_SUFFIX
from app.models.llm.decision import (
    DECISION_QUESTION_ID,
    DecisionContent,
    DecisionOutput,
)
from app.models.llm.response import AudioContent, AudioOutput
from app.services.llm.providers.base import BaseProvider, ContentPart, MultiModalInput

logger = logging.getLogger(__name__)


class _GeminiDecisionAnswer(TypedDict):
    choice: str
    confidence: NotRequired[float]
    probabilities: NotRequired[dict[str, float]]


class _GeminiPromptFeedback(TypedDict, total=False):
    block_reason: str
    block_reason_message: str


class _GeminiDecisionUsage(TypedDict, total=False):
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int


class _GeminiDecisionResponse(TypedDict):
    """JSON body of POST /v1beta/decisions; only the fields Kaapi reads."""

    answers: NotRequired[dict[str, _GeminiDecisionAnswer]]
    prompt_feedback: NotRequired[_GeminiPromptFeedback]
    usage: NotRequired[_GeminiDecisionUsage]


class GoogleAIProvider(BaseProvider):
    def __init__(self, client: genai.Client):
        """Initialize Google AI provider with client.

        Args:
            client: Google AI client instance
        """
        super().__init__(client)
        self.client = client

    @staticmethod
    def create_client(credentials: dict[str, Any]) -> Any:
        if "api_key" not in credentials:
            raise ValueError("API Key for Google Gemini Not Set")
        # Interactions reads `attempts` as the retry count; files.upload as total attempts.
        return genai.Client(
            api_key=credentials["api_key"],
            http_options=genai_types.HttpOptions(
                retry_options=genai_types.HttpRetryOptions(attempts=3)
            ),
        )

    @staticmethod
    def format_parts(
        parts: list[ContentPart],
    ) -> list[dict[str, Any]]:
        """Render Kaapi content parts as Interactions content items."""
        items: list[dict[str, Any]] = []
        for part in parts:
            if isinstance(part, TextContent):
                items.append({"type": "text", "text": part.value})
                continue

            if isinstance(part, ImageContent):
                item: dict[str, Any] = {"type": "image"}
            elif isinstance(part, PDFContent):
                item = {"type": "document"}
            else:
                continue

            if part.format == "base64":
                item["data"] = part.value
            else:
                item["uri"] = part.value
            if part.mime_type:
                item["mime_type"] = part.mime_type
            items.append(item)
        return items

    @staticmethod
    def _extract_usage(interaction: Interaction, provider: str) -> Usage:
        usage = interaction.usage
        if usage is None:
            logger.warning(
                f"[GoogleAIProvider._extract_usage] Interaction missing usage, using zeros | "
                f"provider={provider}, interaction_id={interaction.id}"
            )
            return Usage(
                input_tokens=0, output_tokens=0, total_tokens=0, reasoning_tokens=0
            )

        return Usage(
            input_tokens=usage.total_input_tokens or 0,
            output_tokens=usage.total_output_tokens or 0,
            total_tokens=usage.total_tokens or 0,
            reasoning_tokens=usage.total_thought_tokens or 0,
        )

    @staticmethod
    def create_interaction(
        client: genai.Client, request: dict[str, Any]
    ) -> Interaction:
        interaction = client.interactions.create(**request)
        # create() is typed Interaction | Stream; we never pass stream=True.
        if not isinstance(interaction, Interaction):
            raise RuntimeError(
                f"[GoogleAIProvider.create_interaction] Expected an Interaction, "
                f"got {type(interaction).__name__}"
            )
        return interaction

    @classmethod
    def build_text_request(
        cls,
        params: dict[str, Any],
        model: str,
        resolved_input: str | list[ContentPart] | MultiModalInput,
    ) -> dict[str, Any]:
        """Build the Interactions request shared by the AI Studio and GCP text paths."""
        if isinstance(resolved_input, MultiModalInput):
            content = cls.format_parts(resolved_input.parts)
        elif isinstance(resolved_input, list):
            content = cls.format_parts(resolved_input)
        else:
            content = [{"type": "text", "text": resolved_input}]

        request: dict[str, Any] = {
            "model": model,
            "input": [{"type": "user_input", "content": content}],
        }

        instructions = params.get("instructions")
        if instructions:
            request["system_instruction"] = instructions

        # Kaapi configs carry thinking_config.thinking_level; native configs use reasoning.
        thinking_level = (params.get("thinking_config") or {}).get(
            "thinking_level"
        ) or params.get("reasoning")
        max_output_tokens = params.get("max_output_tokens")
        generation_config: dict[str, Any] = {}
        if thinking_level:
            generation_config["thinking_level"] = thinking_level
        if max_output_tokens is not None:
            generation_config["max_output_tokens"] = max_output_tokens
        if generation_config:
            request["generation_config"] = generation_config

        # The bare-schema form is enforced on Gemini 2.5 and 3; the typed
        # {"type": "text", "schema": ...} wrapper is silently ignored on 2.5.
        output_schema = params.get("output_schema")
        if output_schema:
            request["response_mime_type"] = "application/json"
            request["response_format"] = output_schema

        return request

    def _execute_stt(
        self,
        completion_config: NativeCompletionConfig,
        resolved_input: "AudioRef",
        include_provider_raw_response: bool = False,
    ) -> tuple[LLMCallResponse | None, str | None]:
        """Execute speech-to-text completion using Google AI.

        Args:
            completion_config: Configuration for the completion request
            resolved_input: ``AudioRef``; materialized to a temp file because the
                google-genai SDK's ``files.upload`` expects a filesystem path.
            include_provider_raw_response: Whether to include raw provider response

        Returns:
            Tuple of (LLMCallResponse, error_message)
        """
        provider = completion_config.provider
        generation_params = completion_config.params

        if not isinstance(resolved_input, AudioRef):
            error_message = (
                f"[KAAPI] STT validation failed: {provider} STT requires an "
                f"AudioRef input, but received {type(resolved_input).__name__}. "
                f"Ensure the audio is uploaded and resolved before invoking STT."
            )
            logger.warning(
                f"[GoogleAIProvider._execute_stt] {error_message} | provider={provider}"
            )
            return None, error_message

        model = generation_params.get("model") or DEFAULT_STT_MODEL
        instructions = generation_params.get("instructions", "")
        input_language = generation_params.get("input_language") or "auto"
        output_language = generation_params.get("output_language")
        thinking_level = generation_params.get("thinking_level") or "low"

        if input_language == "auto":
            lang_instruction = (
                "Detect the spoken language automatically and transcribe the audio"
            )
        else:
            lang_instruction = f"Transcribe the audio from {input_language} in the native script of {input_language}"

        if output_language and output_language != input_language:
            lang_instruction += f" and translate to {output_language} in the native script of {output_language} and only return transcribed script in {output_language}."

        forced_transcription_text = "Only return transcribed text and no other text."
        if instructions:
            merged_instruction = (
                f"{instructions}. {lang_instruction}. {forced_transcription_text}"
            )
        else:
            merged_instruction = f"{lang_instruction}. {forced_transcription_text}"

        # Materialize the AudioRef to a temp file so the genai SDK can upload it.
        with resolved_input.to_path() as audio_path:
            gemini_file = self.client.files.upload(file=audio_path)

        interaction = self.create_interaction(
            self.client,
            {
                "model": model,
                "input": [
                    {
                        "type": "user_input",
                        "content": [
                            {"type": "text", "text": merged_instruction},
                            {
                                "type": "audio",
                                "uri": gemini_file.uri,
                                "mime_type": gemini_file.mime_type,
                            },
                        ],
                    }
                ],
                # remove as its not required for STT
                # "generation_config": {"thinking_level": thinking_level},
            },
        )

        response_id = interaction.id
        if not response_id or interaction.status != "completed":
            error_message = (
                f"[GEMINI] STT interaction did not complete (status="
                f"{interaction.status}, errors={interaction.errors}). Retry the "
                f"request; if the issue persists, contact Kaapi."
            )
            logger.warning(
                f"[GoogleAIProvider._execute_stt] {error_message} | "
                f"provider={provider}, model={model}, response_id={response_id}"
            )
            return None, error_message

        if not interaction.output_text:
            error_message = (
                "[GEMINI] STT response is missing transcribed text. Gemini "
                "returned an empty result — verify the audio is audible and in "
                "a supported format, then retry. If the issue persists, "
                "contact Kaapi."
            )
            logger.warning(
                f"[GoogleAIProvider._execute_stt] {error_message} | "
                f"provider={provider}, model={model}, response_id={response_id}"
            )
            return None, error_message

        llm_response = LLMCallResponse(
            response=LLMResponse(
                provider_response_id=response_id,
                model=interaction.model or model,
                provider=provider,
                output=TextOutput(
                    content=TextContent(
                        value=interaction.output_text, language_code=output_language
                    )
                ),
            ),
            usage=self._extract_usage(interaction, provider),
        )

        if include_provider_raw_response:
            llm_response.provider_raw_response = interaction.model_dump(mode="json")

        logger.info(
            f"[GoogleAIProvider._execute_stt] Successfully generated STT response | "
            f"request_id={response_id}, provider={provider}, model={model}"
        )

        return llm_response, None

    def _execute_tts(
        self,
        completion_config: NativeCompletionConfig,
        resolved_input: str,
        include_provider_raw_response: bool = False,
    ) -> tuple[LLMCallResponse | None, str | None]:
        """Execute text-to-speech completion using Google AI.

        Args:
            completion_config: Configuration for the completion request
            resolved_input: Text string to synthesize
            include_provider_raw_response: Whether to include raw provider response

        Returns:
            Tuple of (LLMCallResponse, error_message)
        """
        provider = completion_config.provider
        generation_params = completion_config.params

        if not isinstance(resolved_input, str):
            error_message = (
                f"[KAAPI] TTS validation failed: {provider} TTS requires a text "
                f"string as input, but received {type(resolved_input).__name__}. "
                f"Provide the text to synthesize as a plain string."
            )
            logger.warning(
                f"[GoogleAIProvider._execute_tts] {error_message} | provider={provider}"
            )
            return None, error_message

        if not resolved_input.strip():
            error_message = (
                "[KAAPI] TTS validation failed: text input is empty or "
                "whitespace-only. Provide non-empty text to synthesize."
            )
            logger.warning(
                f"[GoogleAIProvider._execute_tts] {error_message} | provider={provider}"
            )
            return None, error_message

        model = generation_params.get("model") or DEFAULT_TTS_MODEL
        voice = generation_params.get("voice") or DEFAULT_TTS_VOICE
        # Optional: Gemini auto-detects the language from the script when unset.
        language = generation_params.get("language")
        response_format = generation_params.get("response_format", "wav")

        provider_specific = generation_params.get("provider_specific", {})
        gemini_params = provider_specific.get("gemini", {})
        director_notes = gemini_params.get("director_notes", "")

        transcript: dict[str, Any] = {
            "type": "text",
            "text": f"<transcript>{resolved_input}</transcript>",
        }
        if director_notes:
            transcript["annotations"] = [
                {"type": "speech_metadata", "style": director_notes}
            ]

        speech_config: dict[str, Any] = {"voice": voice}
        if language:
            speech_config["language"] = language

        interaction = self.create_interaction(
            self.client,
            {
                "model": model,
                "input": [{"type": "user_input", "content": [transcript]}],
                "generation_config": {"speech_config": [speech_config]},
                "response_format": {"type": "audio"},
            },
        )

        response_id = interaction.id
        if not response_id or interaction.status != "completed":
            error_message = (
                f"[GEMINI] TTS interaction did not complete (status="
                f"{interaction.status}, errors={interaction.errors}). Retry the "
                f"request; if the issue persists, contact Kaapi."
            )
            logger.warning(
                f"[GoogleAIProvider._execute_tts] {error_message} | "
                f"provider={provider}, model={model}, response_id={response_id}"
            )
            return None, error_message

        if interaction.output_audio is None:
            error_message = (
                "[GEMINI] Failed to extract audio bytes from TTS response: "
                "Gemini was unable to generate audio from the provided input. "
                "Ensure the input text is properly formatted and does not "
                "contain escape characters or unsupported control sequences. "
                "If the issue persists after input normalization, contact Kaapi."
            )
            logger.warning(
                f"[GoogleAIProvider._execute_tts] {error_message} | "
                f"provider={provider}, model={model}, response_id={response_id}"
            )
            return None, error_message

        if not interaction.output_audio.data:
            error_message = (
                "[GEMINI] TTS response is missing generated audio data. This is "
                "typically a Gemini server-side error. Wait a minute and retry; "
                "if the issue persists, contact Kaapi."
            )
            logger.warning(
                f"[GoogleAIProvider._execute_tts] {error_message} | "
                f"provider={provider}, model={model}, response_id={response_id}"
            )
            return None, error_message

        # Preview TTS models reject audio/l16, so the WAV that 3.8+ returns is
        # unwrapped here instead of requested as PCM.
        raw_audio_bytes = strip_wav_header(
            base64.b64decode(interaction.output_audio.data)
        )

        actual_format = "wav"
        if response_format == "mp3":
            converted_bytes, convert_error = convert_pcm_to_mp3(raw_audio_bytes)
            if convert_error:
                error_message = (
                    f"[KAAPI] Post-processing failure: unable to convert "
                    f"Gemini PCM audio to MP3 ({convert_error}). Falling "
                    f"back to WAV is possible by setting response_format='wav'."
                )
                logger.error(
                    f"[GoogleAIProvider._execute_tts] {error_message} | "
                    f"provider={provider}, model={model}, pcm_bytes={len(raw_audio_bytes)}"
                )
                return None, error_message
            encoded_content = base64.b64encode(converted_bytes or b"").decode("ascii")
            actual_format = "mp3"

        elif response_format == "ogg":
            converted_bytes, convert_error = convert_pcm_to_ogg(raw_audio_bytes)
            if convert_error:
                error_message = (
                    f"[KAAPI] Post-processing failure: unable to convert "
                    f"Gemini PCM audio to OGG ({convert_error}). Falling "
                    f"back to WAV is possible by setting response_format='wav'."
                )
                logger.error(
                    f"[GoogleAIProvider._execute_tts] {error_message} | "
                    f"provider={provider}, model={model}, pcm_bytes={len(raw_audio_bytes)}"
                )
                return None, error_message
            encoded_content = base64.b64encode(converted_bytes or b"").decode("ascii")
            actual_format = "ogg"

        else:
            if response_format and response_format != "wav":
                logger.warning(
                    f"[GoogleAIProvider._execute_tts] Unsupported response_format "
                    f"'{response_format}', returning native WAV | provider={provider}"
                )
            encoded_content = base64.b64encode(pcm_to_wav(raw_audio_bytes)).decode(
                "ascii"
            )

        llm_response = LLMCallResponse(
            response=LLMResponse(
                provider_response_id=response_id,
                model=interaction.model or model,
                provider=provider,
                output=AudioOutput(
                    content=AudioContent(
                        format="base64",
                        value=encoded_content,
                        mime_type=f"audio/{actual_format}",
                    )
                ),
            ),
            usage=self._extract_usage(interaction, provider),
        )

        if include_provider_raw_response:
            llm_response.provider_raw_response = interaction.model_dump(mode="json")

        logger.info(
            f"[GoogleAIProvider._execute_tts] Successfully generated TTS response | "
            f"request_id={response_id}, provider={provider}, model={model}, audio_size={len(raw_audio_bytes)} bytes"
        )

        return llm_response, None

    def _execute_text(
        self,
        completion_config: NativeCompletionConfig,
        resolved_input: str | list[ContentPart] | MultiModalInput,
        include_provider_raw_response: bool = False,
    ) -> tuple[LLMCallResponse | None, str | None]:
        provider = completion_config.provider
        params = completion_config.params
        model = params.get("model") or DEFAULT_TEXT_MODELS["google"]

        request = self.build_text_request(params, model, resolved_input)
        knowledge_base_ids = params.get("knowledge_base_ids")
        if knowledge_base_ids:
            request["tools"] = [
                {"type": "file_search", "file_search_store_names": knowledge_base_ids}
            ]

        interaction = self.create_interaction(self.client, request)

        response_id = interaction.id
        if not response_id or interaction.status != "completed":
            error_message = (
                f"[GEMINI] Text interaction did not complete (status="
                f"{interaction.status}, errors={interaction.errors}). This "
                f"typically means the response was blocked by Gemini's safety "
                f"filters or failed upstream. Review the prompt, then retry."
            )
            logger.warning(
                f"[GoogleAIProvider._execute_text] {error_message} | "
                f"provider={provider}, model={model}, response_id={response_id}"
            )
            return None, error_message

        if not interaction.output_text:
            error_message = (
                f"[GEMINI] Text response is missing generated content "
                f"(status={interaction.status}). This typically means the "
                f"model returned no text output — e.g. the response was blocked "
                f"by Gemini's safety filters or consumed by thinking tokens. "
                f"Review the prompt and token limits, then retry."
            )
            logger.warning(
                f"[GoogleAIProvider._execute_text] {error_message} | "
                f"provider={provider}, model={model}, response_id={response_id}"
            )
            return None, error_message

        llm_response = LLMCallResponse(
            response=LLMResponse(
                provider_response_id=response_id,
                model=interaction.model or model,
                provider=provider,
                output=TextOutput(content=TextContent(value=interaction.output_text)),
            ),
            usage=self._extract_usage(interaction, provider),
        )
        if include_provider_raw_response:
            llm_response.provider_raw_response = interaction.model_dump(mode="json")

        logger.info(
            f"[GoogleAIProvider._execute_text] Successfully generated text response | "
            f"request_id={response_id}, provider={provider}, model={model}"
        )
        return llm_response, None

    def _execute_decision(
        self,
        completion_config: NativeCompletionConfig,
        resolved_input: str | list[ContentPart] | MultiModalInput,
        include_provider_raw_response: bool = False,
    ) -> tuple[LLMCallResponse | None, str | None]:
        """Ask one Decision question; SDK errors bubble up to `execute`."""
        # Client-facing name (google-aistudio), not the internal native one.
        provider = completion_config.provider.removesuffix(NATIVE_PROVIDER_SUFFIX)
        params = completion_config.params
        model = params["model"]
        parts: list[ContentPart]
        if isinstance(resolved_input, MultiModalInput):
            parts = list(resolved_input.parts)
        elif isinstance(resolved_input, list):
            parts = list(resolved_input)
        else:
            text_part: ContentPart = TextContent(value=resolved_input)
            parts = [text_part]

        # client.decisions arrives in google-genai 3.x; the 2.x client's request()
        # keeps auth and retries, and already targets v1beta, the only version serving it.
        http_response = (
            self.client._api_client.request(  # pyright: ignore[reportPrivateUsage]
                "post",
                "decisions",
                {
                    "model": model,
                    "input": self.format_parts(parts),
                    "questions": params["questions"],
                },
            )
        )
        if not http_response.body:
            error_message = (
                "[GEMINI] Decision response was empty. Retry the request; if the "
                "issue persists, contact Kaapi."
            )
            logger.warning(
                f"[GoogleAIProvider._execute_decision] {error_message} | "
                f"provider={provider}, model={model}"
            )
            return None, error_message
        response = cast(_GeminiDecisionResponse, json.loads(http_response.body))

        feedback = response.get("prompt_feedback", {})
        block_reason = feedback.get("block_reason")
        answer = response.get("answers", {}).get(DECISION_QUESTION_ID)
        if block_reason or answer is None:
            error_message = (
                f"[GEMINI] Input blocked by Gemini (block_reason={block_reason}): "
                f"{feedback.get('block_reason_message', '')}. Review the input and retry."
                if block_reason
                else "[GEMINI] Decision response had no answer. Retry the request; if "
                "the issue persists, contact Kaapi."
            )
            logger.warning(
                f"[GoogleAIProvider._execute_decision] {error_message} | "
                f"provider={provider}, model={model}"
            )
            return None, error_message

        usage = response.get("usage", {})
        llm_response = DecisionCallResponse(
            response=DecisionLLMResponse(
                provider_response_id=f"google-aistudio-decision-{uuid.uuid4().hex}",
                model=model,
                provider=provider,
                output=DecisionOutput(
                    content=DecisionContent(
                        decision_type=params["decision_type"],
                        choice=answer["choice"],
                        confidence=answer.get("confidence"),
                        probabilities=answer.get("probabilities", {}),
                    )
                ),
            ),
            usage=Usage(
                input_tokens=usage.get("total_input_tokens", 0),
                output_tokens=usage.get("total_output_tokens", 0),
                total_tokens=usage.get("total_tokens", 0),
            ),
        )
        if include_provider_raw_response:
            llm_response.provider_raw_response = cast(dict[str, object], response)

        logger.info(
            f"[GoogleAIProvider._execute_decision] Decision answered | "
            f"provider={provider}, model={model}, choice={answer['choice']}"
        )
        return llm_response, None

    def execute(
        self,
        completion_config: NativeCompletionConfig,
        query: QueryParams,
        resolved_input: str | list[ContentPart] | MultiModalInput,
        include_provider_raw_response: bool = False,
    ) -> tuple[LLMCallResponse | None, str | None]:
        provider = completion_config.provider
        completion_type = completion_config.type
        try:
            if completion_type == CompletionType.STT:
                return self._execute_stt(
                    completion_config=completion_config,
                    resolved_input=resolved_input,
                    include_provider_raw_response=include_provider_raw_response,
                )
            elif completion_type == CompletionType.TTS:
                return self._execute_tts(
                    completion_config=completion_config,
                    resolved_input=resolved_input,
                    include_provider_raw_response=include_provider_raw_response,
                )

            elif completion_type == CompletionType.TEXT:
                return self._execute_text(
                    completion_config=completion_config,
                    resolved_input=resolved_input,
                    include_provider_raw_response=include_provider_raw_response,
                )

            elif completion_type == CompletionType.DECISION:
                return self._execute_decision(
                    completion_config=completion_config,
                    resolved_input=resolved_input,
                    include_provider_raw_response=include_provider_raw_response,
                )

        except TypeError as e:
            # handle unexpected arguments gracefully
            error_message = (
                f"[KAAPI] Invalid or unexpected parameter in Config: {str(e)}. "
                f"Review the completion config; one of the parameters does not "
                f"match the provider's expected signature."
            )
            logger.warning(
                f"[GoogleAIProvider.execute] {error_message} | "
                f"provider={provider}, type={completion_type}",
                exc_info=True,
            )
            return None, error_message

        except interactions_errors.APIStatusError as e:
            code = e.status_code
            if code == 429:
                error_message = (
                    f"[GEMINI] Rate limit / quota exceeded (code: 429): "
                    f"{e.message}. You have hit Gemini's per-minute or per-day "
                    f"quota for this model. Wait at least 1 minute and retry; "
                    f"if the issue persists, request a quota increase from "
                    f"Google or contact Kaapi."
                )
            elif code in (401, 403):
                error_message = (
                    f"[GEMINI] Authentication / permission denied (code: "
                    f"{code}): {e.message}. Verify the Gemini API key is valid, "
                    f"not expired, and has access to the requested model and "
                    f"project."
                )
            elif code == 404:
                error_message = (
                    f"[GEMINI] Resource not found (code: 404): {e.message}. "
                    f"Check that the model name and any referenced IDs in "
                    f"your config are correct and available in your region."
                )
            elif code == 400:
                error_message = (
                    f"[GEMINI] Bad request (code: 400): {e.message}. Review "
                    f"your config parameters and input payload — the request "
                    f"shape, model, or content may be invalid for this Gemini "
                    f"endpoint."
                )
            elif code is not None and code >= 500:
                error_message = (
                    f"[GEMINI] Server error (code: {code}): {e.message}. This "
                    f"is typically transient (Gemini overloaded, internal "
                    f"error, or deadline exceeded) — retry in a few seconds. "
                    f"If the issue persists, contact Kaapi."
                )
            else:
                error_message = (
                    f"[GEMINI] Client error (code: {code}): {e.message}. "
                    f"Review the request configuration; if the issue persists, "
                    f"contact Kaapi."
                )
            logger.warning(
                f"[GoogleAIProvider.execute] {error_message} | "
                f"provider={provider}, type={completion_type}",
                exc_info=True,
            )
            return None, error_message

        except interactions_errors.APIConnectionError as e:
            error_message = (
                f"[KAAPI] Could not reach Gemini ({type(e).__name__}): {e}. "
                f"Retry the request; if the issue persists, contact Kaapi."
            )
            logger.error(
                f"[GoogleAIProvider.execute] {error_message} | "
                f"provider={provider}, type={completion_type}",
                exc_info=True,
            )
            return None, error_message

        except genai_errors.ClientError as e:
            code = e.code
            status = e.status or ""
            msg = e.message or str(e)
            if code == 429:
                error_message = (
                    f"[GEMINI] Rate limit / quota exceeded (code: 429 "
                    f"{status}): {msg}. You have hit Gemini's per-minute or "
                    f"per-day quota for this model. Wait at least 1 minute "
                    f"and retry; if the issue persists, request a quota "
                    f"increase from Google or contact Kaapi."
                )
            elif code == 403:
                error_message = (
                    f"[GEMINI] Authentication / permission denied (code: 403 "
                    f"{status}): {msg}. Verify the Gemini API key is valid, "
                    f"not expired, and has access to the requested model and "
                    f"project."
                )
            elif code == 404:
                error_message = (
                    f"[GEMINI] Resource not found (code: 404 {status}): {msg}. "
                    f"Check that the model name and any referenced IDs in "
                    f"your config are correct and available in your region."
                )
            elif code == 400:
                error_message = (
                    f"[GEMINI] Bad request (code: 400 {status}): {msg}. "
                    f"Review your config parameters and input payload — the "
                    f"request shape, model, or content may be invalid for "
                    f"this Gemini endpoint."
                )
            else:
                error_message = (
                    f"[GEMINI] Client error (code: {code} {status}): {msg}. "
                    f"Review the request configuration; if the issue persists, "
                    f"contact Kaapi."
                )
            logger.warning(
                f"[GoogleAIProvider.execute] {error_message} | "
                f"provider={completion_config.provider}, type={completion_type}",
                exc_info=True,
            )
            return None, error_message

        except genai_errors.ServerError as e:
            error_message = (
                f"[GEMINI] Server error (code: {e.code} {e.status or ''}): "
                f"{e.message or str(e)}. This is typically transient (Gemini "
                f"overloaded, internal error, or deadline exceeded) — retry "
                f"in a few seconds. If the issue persists, contact Kaapi."
            )
            logger.error(
                f"[GoogleAIProvider.execute] {error_message} | "
                f"provider={completion_config.provider}, type={completion_type}",
                exc_info=True,
            )
            return None, error_message

        except genai_errors.UnknownApiResponseError as e:
            error_message = (
                f"[GEMINI] Returned a malformed or unparseable response: {e}. "
                f"This indicates an unexpected payload shape from Gemini — "
                f"retry the request. If the issue persists, contact Kaapi."
            )
            logger.warning(
                f"[GoogleAIProvider.execute] {error_message} | "
                f"provider={completion_config.provider}, type={completion_type}",
                exc_info=True,
            )
            return None, error_message

        except genai_errors.APIError as e:
            # Catch-all for any APIError subclass not handled above
            error_message = (
                f"[GEMINI] API error (code: {getattr(e, 'code', 'unknown')} "
                f"{getattr(e, 'status', '') or ''}): "
                f"{getattr(e, 'message', None) or str(e)}. If this persists, "
                f"contact Kaapi."
            )
            logger.warning(
                f"[GoogleAIProvider.execute] {error_message} | "
                f"provider={completion_config.provider}, type={completion_type}",
                exc_info=True,
            )
            return None, error_message

        except Exception as e:
            error_message = (
                f"[KAAPI] Unexpected error while executing Gemini "
                f"{completion_type or 'request'}: {str(e)}. This was not "
                f"raised by the Gemini SDK directly — likely a Kaapi-side "
                f"failure. Contact Kaapi if the issue persists."
            )
            logger.error(
                f"[GoogleAIProvider.execute] {error_message} | provider={provider}",
                exc_info=True,
            )
            return None, error_message

        error_message = (
            f"[KAAPI] Unsupported completion type '{completion_type}' for "
            f"Gemini. Use one of: text, stt, tts, decision."
        )
        logger.warning(
            f"[GoogleAIProvider.execute] {error_message} | provider={provider}"
        )
        return None, error_message
