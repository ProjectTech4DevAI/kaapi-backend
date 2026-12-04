"""
Unit tests for LLM parameter mapping functions.

Tests the transformation of Kaapi-abstracted parameters to provider-native formats.
Covers real-world scenarios, edge cases, and provider-specific requirements.
"""

import pytest
from sqlmodel import Session

from app.crud.model_config import is_reasoning_model
from app.models.llm.constants import (
    DEFAULT_ELEVENLABS_TTS_MODEL,
    DEFAULT_TEXT_MODELS,
)
from app.models.llm.request import (
    NativeCompletionConfig,
    STTLLMParams,
    TextLLMParams,
    TTSLLMParams,
    build_kaapi_completion_config,
)
from app.services.llm.mappers import (
    _convert_json_schema_to_google,
    _ensure_anthropic_strict_schema,
    _ensure_openai_strict_schema,
    _strip_additional_properties,
    bcp47_to_elevenlabs_lang,
    map_kaapi_to_anthropic_params,
    map_kaapi_to_elevenlabs_params,
    map_kaapi_to_google_params,
    map_kaapi_to_openai_params,
    map_kaapi_to_sarvam_params,
    transform_kaapi_config_to_native,
    voice_to_id,
)
from app.tests.utils.test_data import build_decision_config_blob
from app.tests.utils.test_data import OPENAI_DEFAULT_MODEL


class TestMapKaapiToOpenAIParams:
    """Test cases for map_kaapi_to_openai_params function."""

    def test_omitted_model_maps_against_the_resolved_default(self, db: Session):
        """An omitted model still runs on the default, so reasoning support must be
        decided from the resolved default rather than from a bare None."""
        result, warnings = map_kaapi_to_openai_params(
            session=db, kaapi_params={"effort": "high", "temperature": 0.7}
        )

        assert result["model"] == DEFAULT_TEXT_MODELS["openai"]
        assert result["reasoning"] == {"effort": "high"}
        assert "temperature" not in result
        assert any("temperature" in warning for warning in warnings)

    def test_default_model_suppresses_sampling_params(self, db: Session):
        """The default moved from a temperature model to a reasoning one, so a caller
        still sending temperature/top_p must have both dropped, not forwarded."""
        result, warnings = map_kaapi_to_openai_params(
            session=db, kaapi_params={"temperature": 0.7, "top_p": 0.9}
        )

        assert result["model"] == DEFAULT_TEXT_MODELS["openai"]
        assert "temperature" not in result
        assert "top_p" not in result
        assert any("temperature" in warning for warning in warnings)
        assert any("top_p" in warning for warning in warnings)

    def test_default_model_is_reasoning_capable(self, db: Session):
        """Guards the premise of the two tests above: if the OpenAI default ever moves
        back to a sampling model, they would pass for the wrong reason."""
        assert is_reasoning_model(
            session=db, provider="openai", model_name=DEFAULT_TEXT_MODELS["openai"]
        )

    def test_basic_model_mapping(self, db: Session):
        """Test basic model parameter mapping."""
        kaapi_params = TextLLMParams(model="gpt-4o")

        result, warnings = map_kaapi_to_openai_params(
            session=db, kaapi_params=kaapi_params.model_dump(exclude_none=True)
        )

        # Unset temperature is dropped from the dump (ParamSerialization),
        # so the provider decides the default — never a temperature the user didn't set.
        assert result == {"model": "gpt-4o"}
        assert warnings == []

    def test_explicit_temperature_forwarded(self, db: Session):
        kaapi_params = TextLLMParams(model="gpt-4o", temperature=0.7)

        result, warnings = map_kaapi_to_openai_params(
            session=db, kaapi_params=kaapi_params.model_dump(exclude_none=True)
        )

        assert result == {"model": "gpt-4o", "temperature": 0.7}
        assert warnings == []

    def test_reasoning_mapping_for_reasoning_models(self, db: Session):
        """Test reasoning parameter mapping to OpenAI format for reasoning-capable models."""
        kaapi_params = TextLLMParams(
            model=OPENAI_DEFAULT_MODEL,
            reasoning="high",
        )

        result, warnings = map_kaapi_to_openai_params(
            session=db, kaapi_params=kaapi_params.model_dump(exclude_none=True)
        )

        assert result["model"] == OPENAI_DEFAULT_MODEL
        assert result["reasoning"] == {"effort": "high"}
        assert "temperature" not in result
        # Unset temperature never reaches the mapper, so no spurious
        # "suppressed" warning for reasoning models (explicit-temperature
        # suppression is covered by test_temperature_suppressed_for_reasoning_models).
        assert warnings == []

    def test_knowledge_base_ids_mapping(self, db: Session):
        """Test knowledge_base_ids mapping to OpenAI tools format."""
        kaapi_params = TextLLMParams(
            model="gpt-4o",
            knowledge_base_ids=["vs_abc123", "vs_def456"],
            max_num_results=50,
        )

        result, warnings = map_kaapi_to_openai_params(
            session=db, kaapi_params=kaapi_params.model_dump(exclude_none=True)
        )

        assert result["model"] == "gpt-4o"
        assert "tools" in result
        assert len(result["tools"]) == 1
        assert result["tools"][0]["type"] == "file_search"
        assert result["tools"][0]["vector_store_ids"] == ["vs_abc123", "vs_def456"]
        assert result["tools"][0]["max_num_results"] == 50
        assert warnings == []

    def test_knowledge_base_ids_do_not_add_include(self, db: Session):
        # Batch API bodies reject `include`.
        kaapi_params = TextLLMParams(model="gpt-4o", knowledge_base_ids=["vs_abc123"])

        result, warnings = map_kaapi_to_openai_params(
            session=db, kaapi_params=kaapi_params.model_dump(exclude_none=True)
        )

        assert result["tools"][0]["type"] == "file_search"
        assert "include" not in result

    def test_temperature_suppressed_for_reasoning_models(self, db: Session):
        """Test that temperature is suppressed with warning for reasoning models when reasoning is set."""
        kaapi_params = TextLLMParams(
            model=OPENAI_DEFAULT_MODEL,
            temperature=0.7,
            reasoning="high",
        )

        result, warnings = map_kaapi_to_openai_params(
            session=db, kaapi_params=kaapi_params.model_dump(exclude_none=True)
        )

        assert result["model"] == OPENAI_DEFAULT_MODEL
        assert result["reasoning"] == {"effort": "high"}
        assert "temperature" not in result
        assert len(warnings) == 1
        assert "temperature" in warnings[0].lower()
        assert "suppressed" in warnings[0]

    def test_reasoning_suppressed_for_non_reasoning_models(self, db: Session):
        """Test that reasoning is suppressed with warning for non-reasoning models."""
        kaapi_params = TextLLMParams(
            model="gpt-4o",
            reasoning="high",
        )

        result, warnings = map_kaapi_to_openai_params(
            session=db, kaapi_params=kaapi_params.model_dump(exclude_none=True)
        )

        assert result["model"] == "gpt-4o"
        assert "reasoning" not in result
        assert len(warnings) == 1
        assert "reasoning" in warnings[0].lower()
        assert "does not support reasoning" in warnings[0]

    def test_summary_mapping_for_reasoning_models(self, db: Session):
        """Test summary maps into reasoning block alongside effort for reasoning models."""
        kaapi_params = TextLLMParams(
            model=OPENAI_DEFAULT_MODEL,
            effort="high",
            summary="detailed",
        )

        result, warnings = map_kaapi_to_openai_params(
            session=db, kaapi_params=kaapi_params.model_dump(exclude_none=True)
        )

        assert result["model"] == OPENAI_DEFAULT_MODEL
        assert result["reasoning"] == {"effort": "high", "summary": "detailed"}

    def test_top_p_forwarded_for_non_reasoning_models(self, db: Session):
        kaapi_params = TextLLMParams(model="gpt-4o", top_p=0.85)

        result, warnings = map_kaapi_to_openai_params(
            session=db, kaapi_params=kaapi_params.model_dump(exclude_none=True)
        )

        assert result["top_p"] == 0.85
        assert warnings == []

    def test_top_p_suppressed_for_reasoning_models(self, db: Session):
        kaapi_params = TextLLMParams(
            model=OPENAI_DEFAULT_MODEL, top_p=0.9, temperature=None
        )

        result, warnings = map_kaapi_to_openai_params(
            session=db, kaapi_params=kaapi_params.model_dump(exclude_none=True)
        )

        assert "top_p" not in result
        assert len(warnings) == 1
        assert "top_p" in warnings[0]

    def test_output_schema_sets_strict_text_format(self, db: Session):
        result, _ = map_kaapi_to_openai_params(
            session=db,
            kaapi_params={
                "model": "gpt-4o",
                "output_schema": {
                    "type": "object",
                    "properties": {"score": {"type": "integer"}},
                },
            },
        )

        text_format = result["text"]["format"]
        assert text_format["type"] == "json_schema"
        assert text_format["strict"] is True
        assert text_format["schema"]["additionalProperties"] is False
        assert text_format["schema"]["required"] == ["score"]


class TestMapKaapiToGoogleParams:
    """Test cases for map_kaapi_to_google_params function with completion_type."""

    def test_text_completion_basic(self):
        """Test basic text completion parameter mapping."""
        kaapi_params = TextLLMParams(model="gemini-2.5-pro", temperature=0.7)

        result, warnings = map_kaapi_to_google_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="text"
        )

        assert result == {
            "model": "gemini-2.5-pro",
            "video_part_config": {"videoMetadata": {"fps": 1.0}},
            "media_resolution": "MEDIA_RESOLUTION_LOW",
        }
        assert warnings == []

    def test_text_completion_with_reasoning(self):
        """Test text completion with reasoning parameter."""
        kaapi_params = TextLLMParams(
            model="gemini-2.5-pro", reasoning="high", temperature=0.5
        )

        result, warnings = map_kaapi_to_google_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="text"
        )

        assert result["model"] == "gemini-2.5-pro"
        assert result["reasoning"] == "high"
        assert "temperature" not in result
        assert warnings == []

    def test_text_completion_knowledge_base_passthrough(self):
        """knowledge_base_ids pass through for the Gemini FileSearch tool."""
        kaapi_params = TextLLMParams(
            model="gemini-2.5-pro",
            knowledge_base_ids=["fileSearchStores/abc123"],
        )

        result, warnings = map_kaapi_to_google_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="text"
        )

        assert result["model"] == "gemini-2.5-pro"
        assert result["knowledge_base_ids"] == ["fileSearchStores/abc123"]
        assert warnings == []

    def test_text_completion_max_num_results_unsupported(self):
        """max_num_results is OpenAI-only and warned-then-ignored for Gemini."""
        kaapi_params = TextLLMParams(
            model="gemini-2.5-pro",
            knowledge_base_ids=["fileSearchStores/abc123"],
            max_num_results=5,
        )

        result, warnings = map_kaapi_to_google_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="text"
        )

        assert "max_num_results" not in result
        assert len(warnings) == 1
        assert "max_num_results" in warnings[0]

    def test_text_completion_top_p_and_max_output_tokens(self):
        kaapi_params = TextLLMParams(
            model="gemini-2.5-pro", top_p=0.8, max_output_tokens=512
        )

        result, warnings = map_kaapi_to_google_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="text"
        )

        assert "top_p" not in result
        assert result["max_output_tokens"] == 512
        assert warnings == []

    def test_text_completion_temperature_and_top_p_dropped_silently(self):
        kaapi_params = TextLLMParams(model="gemini-2.5-pro", temperature=0.0, top_p=0.5)

        result, warnings = map_kaapi_to_google_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="text"
        )

        assert "temperature" not in result
        assert "top_p" not in result
        assert warnings == []

    def test_stt_completion_drops_temperature_silently(self):
        kaapi_params = STTLLMParams(model="gemini-2.5-pro", temperature=0.3)

        result, warnings = map_kaapi_to_google_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="stt"
        )

        assert "temperature" not in result
        assert warnings == []

    def test_text_completion_thinking_level_maps_to_thinking_config(self):
        kaapi_params = TextLLMParams(model="gemini-2.5-pro", thinking_level="high")

        result, warnings = map_kaapi_to_google_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="text"
        )

        assert result["thinking_config"] == {"thinking_level": "high"}
        assert warnings == []

    def test_enum_output_schema_carries_only_the_camel_case_ordering_key(self):
        """Vertex rejects a payload carrying both ordering spellings; the SDK dump
        only emits the snake_case one for some schemas, and an enum triggers it."""
        result, _ = map_kaapi_to_google_params(
            {
                "model": "gemini-2.5-pro",
                "output_schema": {
                    "type": "object",
                    "properties": {
                        "band": {"type": "string", "enum": ["low", "high"]},
                        "score": {"type": "integer"},
                    },
                    "required": ["band", "score"],
                },
            },
            completion_type="text",
        )

        google_schema = result["output_schema"]
        assert "property_ordering" not in google_schema
        assert google_schema["propertyOrdering"] == ["band", "score"]

    def test_stt_completion_with_instructions(self):
        """Test STT completion with instructions parameter."""
        kaapi_params = STTLLMParams(
            model="gemini-2.5-pro", instructions="Transcribe accurately"
        )

        result, warnings = map_kaapi_to_google_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="stt"
        )

        assert result["model"] == "gemini-2.5-pro"
        assert result["instructions"] == "Transcribe accurately"
        assert result["input_language"] == "auto"  # Default from STTLLMParams
        assert warnings == []

    def test_tts_completion_with_voice(self):
        """Test TTS completion with voice and language parameters."""
        kaapi_params = TTSLLMParams(
            model="gemini-2.5-pro",
            voice="Orus",
            language="en-IN",  # Use supported BCP-47 locale
        )

        result, warnings = map_kaapi_to_google_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="tts"
        )

        assert result["model"] == "gemini-2.5-pro"
        assert result["voice"] == "Orus"
        # Full locale is kept: collapsing en-IN to "en" loses the Indian accent.
        assert result["language"] == "en-IN"
        assert result["response_format"] == "wav"  # Default
        assert warnings == []

    def test_unsupported_completion_type(self):
        """Test that unsupported completion types return error."""
        kaapi_params = {"model": "gemini-2.5-pro"}

        result, warnings = map_kaapi_to_google_params(
            kaapi_params, completion_type="invalid"
        )

        assert result == {}
        assert len(warnings) == 1
        assert "Unsupported completion type" in warnings[0]

    def test_tts_empty_params_uses_smart_defaults(self):
        """Test TTS with empty params uses smart defaults (voice, response_format)."""
        # Simulate empty params after exclude_none=True strips None values
        kaapi_params = {"model": "gemini-2.5-pro"}

        result, warnings = map_kaapi_to_google_params(
            kaapi_params, completion_type="tts"
        )

        assert result["model"] == "gemini-2.5-pro"
        assert result["voice"] == "Kore"  # DEFAULT_TTS_VOICE
        assert result["response_format"] == "wav"  # Default
        assert "language" not in result  # None = auto-detect, not set
        assert warnings == []

    def test_stt_empty_params_uses_smart_defaults(self):
        """Test STT with empty params uses smart defaults (input_language=auto)."""
        kaapi_params = {"model": "gemini-2.5-pro"}

        result, warnings = map_kaapi_to_google_params(
            kaapi_params, completion_type="stt"
        )

        assert result["model"] == "gemini-2.5-pro"
        assert result["input_language"] == "auto"  # Default
        assert "output_language" not in result  # Optional, not set
        assert "instructions" not in result  # Optional, not set
        assert warnings == []

    def test_tts_language_missing_uses_auto_detect(self):
        """Test TTS with missing language parameter (auto-detect behavior)."""
        kaapi_params = TTSLLMParams(
            model="gemini-2.5-pro", voice="Orus", response_format="mp3"
        )
        # language is None by default, gets stripped by exclude_none=True

        result, warnings = map_kaapi_to_google_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="tts"
        )

        assert result["model"] == "gemini-2.5-pro"
        assert result["voice"] == "Orus"
        assert result["response_format"] == "mp3"
        assert "language" not in result  # Not set = auto-detect
        assert warnings == []

    @pytest.mark.parametrize("language", ["fr-FR", "as-IN"])
    def test_tts_unsupported_language_falls_back_to_auto_detect(self, language):
        kaapi_params = TTSLLMParams(
            model="gemini-2.5-pro",
            voice="Kore",
            language=language,
        )

        result, warnings = map_kaapi_to_google_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="tts"
        )

        assert result["model"] == "gemini-2.5-pro"
        assert result["voice"] == "Kore"
        assert result["response_format"] == "wav"
        assert "language" not in result
        assert warnings == [
            f"Unsupported language '{language}' for Gemini TTS, using auto-detect"
        ]

    def test_tts_odia_maps_to_standard_locale(self):
        # Kaapi's canonical Odia tag is the non-standard od-IN.
        kaapi_params = TTSLLMParams(
            model="gemini-2.5-pro", voice="Kore", language="odia"
        )

        result, warnings = map_kaapi_to_google_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="tts"
        )

        assert result["language"] == "or-IN"
        assert warnings == []

    def test_tts_without_language_leaves_it_unset(self):
        kaapi_params = TTSLLMParams(model="gemini-2.5-pro", voice="Kore")

        result, warnings = map_kaapi_to_google_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="tts"
        )

        assert "language" not in result
        assert warnings == []

    def test_tts_indic_language_keeps_full_locale(self):
        kaapi_params = TTSLLMParams(
            model="gemini-2.5-pro", voice="Kore", language="hi-IN"
        )

        result, warnings = map_kaapi_to_google_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="tts"
        )

        assert result["model"] == "gemini-2.5-pro"
        assert result["voice"] == "Kore"
        assert result["language"] == "hi-IN"
        assert result["response_format"] == "wav"  # Default
        assert warnings == []

    def test_stt_with_input_and_output_language(self):
        """Test STT with both input and output language (translation scenario)."""
        kaapi_params = STTLLMParams(
            model="gemini-2.5-pro",
            input_language="hi-IN",
            output_language="en-IN",
        )

        result, warnings = map_kaapi_to_google_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="stt"
        )

        assert result["model"] == "gemini-2.5-pro"
        assert result["input_language"] == "hi-IN"
        assert result["output_language"] == "en-IN"
        assert warnings == []


class TestMapKaapiToSarvamParams:
    """Test cases for map_kaapi_to_sarvam_params function with real-world scenarios."""

    # STT Tests
    def test_stt_basic_with_saarika_model(self):
        """Test STT with saarika model (mode should NOT be set)."""
        kaapi_params = STTLLMParams(model="saarika:v2.5", input_language="hi-IN")

        result, warnings = map_kaapi_to_sarvam_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="stt"
        )

        assert result["model"] == "saarika:v2.5"
        assert result["language_code"] == "hi-IN"
        # mode should NOT be set for saarika models
        assert "mode" not in result
        assert warnings == []

    def test_stt_with_saaras_model_transcribe_mode(self):
        """Test STT with saaras:v3 model (mode SHOULD be set)."""
        kaapi_params = STTLLMParams(model="saaras:v3", input_language="hi-IN")

        result, warnings = map_kaapi_to_sarvam_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="stt"
        )

        assert result["model"] == "saaras:v3"
        assert result["language_code"] == "hi-IN"
        # mode should be set for saaras:v3
        assert result["mode"] == "transcribe"
        assert warnings == []

    def test_stt_with_saaras_model_translate_mode(self):
        """Test STT with saaras:v3 model in translate mode."""
        kaapi_params = STTLLMParams(
            model="saaras:v3", input_language="hi-IN", output_language="en-IN"
        )

        result, warnings = map_kaapi_to_sarvam_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="stt"
        )

        assert result["model"] == "saaras:v3"
        assert result["language_code"] == "hi-IN"
        assert result["mode"] == "translate"
        assert warnings == []

    def test_stt_auto_language_detection(self):
        """Test STT with auto language detection."""
        kaapi_params = STTLLMParams(model="saarika:v2.5", input_language="auto")

        result, warnings = map_kaapi_to_sarvam_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="stt"
        )

        assert result["model"] == "saarika:v2.5"
        assert result["language_code"] == "unknown"
        assert warnings == []

    def test_stt_missing_input_language_defaults_to_unknown(self):
        """Test STT without input_language defaults to 'unknown' for auto-detection."""
        kaapi_params = {"model": "saarika:v2.5"}

        result, warnings = map_kaapi_to_sarvam_params(
            kaapi_params, completion_type="stt"
        )

        assert result["model"] == "saarika:v2.5"
        # Should default to unknown for auto-detection
        assert result["language_code"] == "unknown"
        assert warnings == []

    def test_stt_unsupported_params_generate_warnings(self):
        """Test that unsupported STT parameters generate warnings."""
        kaapi_params = STTLLMParams(
            model="saarika:v2.5",
            input_language="hi-IN",
            instructions="Transcribe carefully",
            temperature=0.5,
            response_format="text",
        )

        result, warnings = map_kaapi_to_sarvam_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="stt"
        )

        assert result["model"] == "saarika:v2.5"
        assert "instructions" not in result
        assert "temperature" not in result
        assert "response_format" not in result
        assert len(warnings) == 3
        assert any("instructions" in w.lower() for w in warnings)
        assert any("temperature" in w.lower() for w in warnings)
        assert any("response_format" in w.lower() for w in warnings)

    # TTS Tests
    def test_tts_basic_with_all_required_params(self):
        """Test TTS with all required parameters."""
        kaapi_params = TTSLLMParams(model="bulbul:v3", voice="Shubh", language="hi-IN")

        result, warnings = map_kaapi_to_sarvam_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="tts"
        )

        assert result["model"] == "bulbul:v3"
        assert result["speaker"] == "Shubh"
        assert result["target_language_code"] == "hi-IN"
        assert warnings == []

    def test_tts_missing_language_returns_error(self):
        """Test that missing language parameter returns error."""
        kaapi_params = {"model": "bulbul:v3", "voice": "Shubh"}

        result, warnings = map_kaapi_to_sarvam_params(
            kaapi_params, completion_type="tts"
        )

        assert result == {}
        assert len(warnings) == 1
        assert "language" in warnings[0].lower()

    def test_tts_optional_voice_parameter(self):
        """Test TTS without voice parameter (should use API default)."""
        kaapi_params = {"model": "bulbul:v3", "language": "hi-IN"}

        result, warnings = map_kaapi_to_sarvam_params(
            kaapi_params, completion_type="tts"
        )

        assert result["model"] == "bulbul:v3"
        assert result["target_language_code"] == "hi-IN"
        # speaker should not be set if not provided (API will use default)
        assert "speaker" not in result
        assert warnings == []

    def test_tts_audio_format_mp3(self):
        """Test TTS with MP3 audio format."""
        kaapi_params = TTSLLMParams(
            model="bulbul:v3", voice="Anushka", language="hi-IN", response_format="mp3"
        )

        result, warnings = map_kaapi_to_sarvam_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="tts"
        )

        assert result["output_audio_codec"] == "mp3"
        assert warnings == []

    def test_tts_audio_format_ogg_maps_to_opus(self):
        """Test TTS with OGG format maps to OPUS (closest supported)."""
        kaapi_params = TTSLLMParams(
            model="bulbul:v3", voice="Shubh", language="hi-IN", response_format="ogg"
        )

        result, warnings = map_kaapi_to_sarvam_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="tts"
        )

        # OGG should map to OPUS (closest match)
        assert result["output_audio_codec"] == "opus"
        assert warnings == []

    def test_tts_audio_format_wav(self):
        """Test TTS with WAV audio format."""
        kaapi_params = TTSLLMParams(
            model="bulbul:v3", voice="Shubh", language="hi-IN", response_format="wav"
        )

        result, warnings = map_kaapi_to_sarvam_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="tts"
        )

        assert result["output_audio_codec"] == "wav"
        assert warnings == []

    # Error / fallback cases
    def test_missing_model_falls_back_to_default(self):
        """Missing model falls back to DEFAULT_SARVAM_TTS_MODEL without warnings."""
        kaapi_params = {"voice": "Shubh", "language": "hi-IN"}

        result, warnings = map_kaapi_to_sarvam_params(
            kaapi_params, completion_type="tts"
        )

        assert result["model"] == "bulbul:v3"
        assert result["speaker"] == "Shubh"
        assert result["target_language_code"] == "hi-IN"
        assert warnings == []

    def test_unsupported_completion_type(self):
        """Test that unsupported completion types return error."""
        kaapi_params = {"model": "saarika:v2.5"}

        result, warnings = map_kaapi_to_sarvam_params(
            kaapi_params, completion_type="invalid"
        )

        assert result == {}
        assert len(warnings) == 1
        assert "Unsupported completion type" in warnings[0]


class TestMapKaapiToElevenlabsParams:
    """Test cases for map_kaapi_to_elevenlabs_params function."""

    # STT Tests
    def test_stt_basic_with_language(self):
        """Test STT with language code."""
        kaapi_params = STTLLMParams(
            model="scribe_v2", input_language="hi-IN", temperature=0.3
        )

        result, warnings = map_kaapi_to_elevenlabs_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="stt"
        )

        assert result["model_id"] == "scribe_v2"
        assert result["language_code"] == "hi"  # BCP-47 conversion
        assert result["temperature"] == 0.3
        assert warnings == []

    def test_stt_auto_language_detection(self):
        """Test STT with auto language detection."""
        kaapi_params = STTLLMParams(model="scribe_v2", input_language="auto")

        result, warnings = map_kaapi_to_elevenlabs_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="stt"
        )

        assert result["model_id"] == "scribe_v2"
        assert result["language_code"] is None
        assert warnings == []

    def test_stt_missing_language_defaults_to_unknown(self):
        """Test STT without language defaults to None for auto-detection."""
        kaapi_params = {"model": "scribe_v2"}

        result, warnings = map_kaapi_to_elevenlabs_params(
            kaapi_params, completion_type="stt"
        )

        assert result["model_id"] == "scribe_v2"
        # No language_code should be set when not provided
        assert "language_code" not in result
        assert warnings == []

    def test_stt_unsupported_language_generates_warning(self):
        """Test STT with unsupported language generates warning."""
        kaapi_params = STTLLMParams(model="scribe_v2", input_language="fr-FR")

        result, warnings = map_kaapi_to_elevenlabs_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="stt"
        )

        assert result["model_id"] == "scribe_v2"
        assert len(warnings) == 1
        assert "Unsupported language" in warnings[0]
        assert "auto-detect" in warnings[0]

    def test_stt_output_language_translation_warning(self):
        """Test STT with different output language generates warning."""
        kaapi_params = STTLLMParams(
            model="scribe_v2", input_language="hi-IN", output_language="en-IN"
        )

        result, warnings = map_kaapi_to_elevenlabs_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="stt"
        )

        assert result["model_id"] == "scribe_v2"
        assert len(warnings) == 1
        assert "output_language" in warnings[0].lower()
        assert "translation" in warnings[0].lower()

    def test_stt_unsupported_instructions_warning(self):
        """Test STT with instructions generates warning."""
        kaapi_params = STTLLMParams(
            model="scribe_v2",
            input_language="hi-IN",
            instructions="Transcribe accurately",
        )

        result, warnings = map_kaapi_to_elevenlabs_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="stt"
        )

        assert result["model_id"] == "scribe_v2"
        assert "instructions" not in result
        assert len(warnings) == 1
        assert "instructions" in warnings[0].lower()

    # TTS Tests
    def test_tts_basic_with_voice_and_language(self):
        """Test TTS with voice and language."""
        kaapi_params = TTSLLMParams(
            model="eleven_turbo_v2", voice="Sarah", language="en-IN"
        )

        result, warnings = map_kaapi_to_elevenlabs_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="tts"
        )

        assert result["model_id"] == "eleven_turbo_v2"
        assert result["voice_id"] == "EXAVITQu4vr4xnSDxMaL"  # Sarah's ID
        assert result["language_code"] == "en"
        assert warnings == []

    def test_tts_missing_voice_returns_error(self):
        """Test that missing voice parameter returns error."""
        kaapi_params = {"model": "eleven_turbo_v2", "language": "en-IN"}

        result, warnings = map_kaapi_to_elevenlabs_params(
            kaapi_params, completion_type="tts"
        )

        assert result == {}
        assert len(warnings) == 1
        assert "voice" in warnings[0].lower()

    def test_tts_unsupported_voice_returns_error(self):
        """Test that unsupported voice returns error."""
        kaapi_params = TTSLLMParams(
            model="eleven_turbo_v2", voice="InvalidVoice", language="en-IN"
        )

        result, warnings = map_kaapi_to_elevenlabs_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="tts"
        )

        assert result == {}
        assert len(warnings) == 1
        assert "Unsupported voice" in warnings[0]

    def test_tts_optional_language_parameter(self):
        """Test TTS without language (should be optional)."""
        kaapi_params = {"model": "eleven_turbo_v2", "voice": "Sarah"}

        result, warnings = map_kaapi_to_elevenlabs_params(
            kaapi_params, completion_type="tts"
        )

        assert result["model_id"] == "eleven_turbo_v2"
        assert result["voice_id"] == "EXAVITQu4vr4xnSDxMaL"
        # language_code should not be set if language not provided
        assert "language_code" not in result
        assert warnings == []

    def test_tts_unsupported_language_generates_warning(self):
        """Test TTS with unsupported language generates warning."""
        kaapi_params = TTSLLMParams(
            model="eleven_turbo_v2", voice="Sarah", language="fr-FR"
        )

        result, warnings = map_kaapi_to_elevenlabs_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="tts"
        )

        assert result["model_id"] == "eleven_turbo_v2"
        assert result["voice_id"] == "EXAVITQu4vr4xnSDxMaL"
        assert "language_code" not in result
        assert len(warnings) == 1
        assert "Unsupported language" in warnings[0]

    def test_tts_audio_format_mp3(self):
        """Test TTS with MP3 format."""
        kaapi_params = TTSLLMParams(
            model="eleven_turbo_v2",
            voice="George",
            language="en-IN",
            response_format="mp3",
        )

        result, warnings = map_kaapi_to_elevenlabs_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="tts"
        )

        assert result["output_format"] == "mp3_44100_128"
        assert warnings == []

    def test_tts_audio_format_wav(self):
        """Test TTS with WAV format."""
        kaapi_params = TTSLLMParams(
            model="eleven_turbo_v2",
            voice="Callum",
            language="en-IN",
            response_format="wav",
        )

        result, warnings = map_kaapi_to_elevenlabs_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="tts"
        )

        assert result["output_format"] == "wav_24000"
        assert warnings == []

    def test_tts_audio_format_ogg_maps_to_opus(self):
        """Test TTS with OGG format maps to OPUS."""
        kaapi_params = TTSLLMParams(
            model="eleven_turbo_v2",
            voice="Liam",
            language="en-IN",
            response_format="ogg",
        )

        result, warnings = map_kaapi_to_elevenlabs_params(
            kaapi_params.model_dump(exclude_none=True), completion_type="tts"
        )

        # OGG maps to OPUS for ElevenLabs
        assert result["output_format"] == "opus_48000_128"
        assert warnings == []

    def test_tts_all_supported_voices(self):
        """Test TTS with all supported voices map correctly."""
        voices = {
            "Sarah": "EXAVITQu4vr4xnSDxMaL",
            "George": "JBFqnCBsd6RMkjVDRZzb",
            "Callum": "N2lVS1w4EtoT3dr4eOWO",
            "Liam": "TX3LPaxmHKxFdv7VOQHJ",
        }

        for voice_name, expected_id in voices.items():
            kaapi_params = TTSLLMParams(
                model="eleven_turbo_v2", voice=voice_name, language="en-IN"
            )

            result, warnings = map_kaapi_to_elevenlabs_params(
                kaapi_params.model_dump(exclude_none=True), completion_type="tts"
            )

            assert result["voice_id"] == expected_id
            assert warnings == []

    # Error / fallback cases
    def test_missing_model_falls_back_to_default(self):
        """Missing model falls back to DEFAULT_ELEVENLABS_TTS_MODEL without warnings."""
        kaapi_params = {"voice": "Sarah", "language": "en-IN"}

        result, warnings = map_kaapi_to_elevenlabs_params(
            kaapi_params, completion_type="tts"
        )

        assert result["model_id"] == DEFAULT_ELEVENLABS_TTS_MODEL
        assert result["voice_id"] == "EXAVITQu4vr4xnSDxMaL"
        assert result["language_code"] == "en"
        assert warnings == []

    def test_unsupported_completion_type(self):
        """Test that unsupported completion types return error."""
        kaapi_params = {"model": "eleven_turbo_v2"}

        result, warnings = map_kaapi_to_elevenlabs_params(
            kaapi_params, completion_type="invalid"
        )

        assert result == {}
        assert len(warnings) == 1
        assert "Unsupported completion type" in warnings[0]


class TestMapKaapiToAnthropicParams:
    """Test cases for map_kaapi_to_anthropic_params."""

    def test_full_text_completion_params_mapped(self):
        """Real-world text-completion payload: every supported Kaapi field
        maps to its Anthropic equivalent, no warnings."""
        kaapi_params = {
            "model": "claude-sonnet-4-6",
            "instructions": "You are a helpful assistant.",
            "max_output_tokens": 1024,
        }

        result, warnings = map_kaapi_to_anthropic_params(kaapi_params)

        assert result == {
            "model": "claude-sonnet-4-6",
            "system": "You are a helpful assistant.",
            "max_tokens": 1024,
        }
        assert warnings == []

    def test_sampling_is_always_dropped_with_a_warning(self):
        """The Messages API returns 400 for a non-default temperature or any top_p."""
        result, warnings = map_kaapi_to_anthropic_params(
            {"model": "claude-sonnet-4-6", "temperature": 0.3, "top_p": 0.9}
        )

        assert "temperature" not in result
        assert "top_p" not in result
        assert len(warnings) == 1
        assert "temperature" in warnings[0]

    def test_default_temperature_dropped_without_a_warning(self):
        """1.0 is Anthropic's own default, so dropping it changes nothing."""
        result, warnings = map_kaapi_to_anthropic_params(
            {"model": "claude-sonnet-4-6", "temperature": 1.0}
        )

        assert "temperature" not in result
        assert warnings == []

    def test_effort_is_unaffected_by_dropped_sampling(self):
        result, warnings = map_kaapi_to_anthropic_params(
            {"model": "claude-opus-4-8", "effort": "high", "temperature": 0.3}
        )

        assert result["output_config"] == {"effort": "high"}
        assert "temperature" not in result
        assert len(warnings) == 1

    def test_missing_model_falls_back_to_default(self):
        """Anthropic requires model — provider falls back to the centralised
        default when caller omits it."""
        result, warnings = map_kaapi_to_anthropic_params({})

        assert result == {"model": DEFAULT_TEXT_MODELS["anthropic"]}
        assert warnings == []

    def test_max_output_tokens_renamed_to_max_tokens(self):
        """Kaapi calls it max_output_tokens; Anthropic Messages API calls it
        max_tokens. The rename is the contract — protect against drift."""
        result, _ = map_kaapi_to_anthropic_params(
            {"model": "claude-sonnet-4-6", "max_output_tokens": 256}
        )
        assert "max_tokens" in result
        assert "max_output_tokens" not in result
        assert result["max_tokens"] == 256

    def test_unsupported_knowledge_base_emits_warning_and_drops_field(self):
        """Anthropic has no managed vector store, so we drop knowledge_base_ids
        and surface a warning the caller can show to users."""
        result, warnings = map_kaapi_to_anthropic_params(
            {
                "model": "claude-sonnet-4-6",
                "knowledge_base_ids": ["kb_1", "kb_2"],
            }
        )

        assert "knowledge_base_ids" not in result
        assert len(warnings) == 1
        assert "knowledge_base_ids" in warnings[0]

    def test_effort_wins_over_the_reasoning_alias(self):
        """effort is canonical; reasoning is only read when effort is absent.
        summary has no Anthropic equivalent and is dropped."""
        result, warnings = map_kaapi_to_anthropic_params(
            {
                "model": "claude-sonnet-4-6",
                "reasoning": "high",
                "effort": "medium",
                "summary": "concise",
            }
        )

        assert result["output_config"] == {"effort": "medium"}
        assert "reasoning" not in result
        assert "summary" not in result
        assert len(warnings) == 1
        assert "summary" in warnings[0]

    def test_reasoning_alias_is_read_as_effort(self):
        result, _ = map_kaapi_to_anthropic_params(
            {"model": "claude-sonnet-4-6", "reasoning": "medium"}
        )
        assert result["output_config"]["effort"] == "medium"

    def test_minimal_effort_is_warned_and_omitted(self):
        """Kaapi/OpenAI expose a "minimal" rung with no Anthropic equivalent."""
        result, warnings = map_kaapi_to_anthropic_params(
            {"model": "claude-sonnet-4-6", "effort": "minimal"}
        )

        assert "output_config" not in result
        assert any("minimal" in warning for warning in warnings)

    def test_output_schema_maps_to_output_config_format(self):
        result, _ = map_kaapi_to_anthropic_params(
            {
                "model": "claude-sonnet-4-6",
                "output_schema": {
                    "type": "object",
                    "properties": {"score": {"type": "integer"}},
                },
            }
        )

        output_format = result["output_config"]["format"]
        assert output_format["type"] == "json_schema"
        assert output_format["schema"]["additionalProperties"] is False

    def test_effort_shares_the_output_config_with_the_schema(self):
        """Structured output and reasoning effort share one container."""
        result, _ = map_kaapi_to_anthropic_params(
            {
                "model": "claude-sonnet-4-6",
                "effort": "high",
                "output_schema": {
                    "type": "object",
                    "properties": {"score": {"type": "integer"}},
                },
            }
        )

        assert result["output_config"]["effort"] == "high"
        assert result["output_config"]["format"]["type"] == "json_schema"

    def test_thinking_container_passes_through(self):
        thinking = {"type": "enabled", "budget_tokens": 4096}

        result, warnings = map_kaapi_to_anthropic_params(
            {"model": "claude-sonnet-4-6", "thinking": thinking}
        )

        assert result["thinking"] == thinking
        assert warnings == []

    def test_thinking_level_is_warned_and_dropped(self):
        """thinking_level is Google-only; Anthropic reads the thinking container."""
        result, warnings = map_kaapi_to_anthropic_params(
            {"model": "claude-sonnet-4-6", "thinking_level": "high"}
        )

        assert "thinking_level" not in result
        assert any("thinking_level" in warning for warning in warnings)

    def test_zero_temperature_is_dropped_not_ignored(self):
        """0.0 is falsy but still a non-default value the API would reject."""
        _, warnings = map_kaapi_to_anthropic_params(
            {"model": "claude-sonnet-4-6", "temperature": 0.0}
        )
        assert len(warnings) == 1

    def test_output_schema_is_reduced_to_the_anthropic_subset(self):
        result, warnings = map_kaapi_to_anthropic_params(
            {
                "model": "claude-sonnet-4-6",
                "output_schema": {
                    "type": "object",
                    "properties": {
                        "score": {"type": "integer", "minimum": 0, "maximum": 10},
                        "tags": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 3,
                        },
                    },
                },
            }
        )

        schema = result["output_config"]["format"]["schema"]
        assert result["output_config"]["format"]["type"] == "json_schema"
        assert schema == {
            "type": "object",
            "additionalProperties": False,
            "required": ["score", "tags"],
            "properties": {
                "score": {
                    "type": "integer",
                    "description": "minimum: 0, maximum: 10",
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                },
            },
        }
        assert warnings == []


class TestSchemaHelpers:
    """Schema shaping shared by the OpenAI, Anthropic and Gemini mappers."""

    def test_strict_schema_forbids_extras_and_requires_every_property(self):
        result = _ensure_openai_strict_schema(
            {"type": "object", "properties": {"name": {"type": "string"}}}
        )

        assert result["additionalProperties"] is False
        assert result["required"] == ["name"]

    def test_strict_schema_recurses_into_nested_objects_and_arrays(self):
        result = _ensure_openai_strict_schema(
            {
                "type": "object",
                "properties": {
                    "address": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "object", "properties": {"x": {}}},
                    },
                },
            }
        )

        assert result["properties"]["address"]["additionalProperties"] is False
        assert result["properties"]["tags"]["items"]["additionalProperties"] is False

    def test_strict_schema_leaves_non_objects_alone(self):
        assert "additionalProperties" not in _ensure_openai_strict_schema(
            {"type": "string"}
        )

    def test_additional_properties_stripped_recursively(self):
        result = _strip_additional_properties(
            {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "child": {"type": "object", "additionalProperties": False},
                    "list": {
                        "type": "array",
                        "items": {"type": "object", "additionalProperties": False},
                    },
                },
            }
        )

        assert "additionalProperties" not in result
        assert "additionalProperties" not in result["properties"]["child"]
        assert "additionalProperties" not in result["properties"]["list"]["items"]

    def test_google_schema_orders_properties_by_required(self):
        result = _convert_json_schema_to_google(
            {
                "type": "object",
                "required": ["score", "reason"],
                "properties": {"score": {"type": "integer"}, "reason": {}},
            }
        )

        assert result["propertyOrdering"] == ["score", "reason"]

    def test_google_schema_ordering_falls_back_to_property_keys(self):
        result = _convert_json_schema_to_google(
            {
                "type": "object",
                "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
            }
        )

        assert result["propertyOrdering"] == ["a", "b"]


class TestEnsureAnthropicStrictSchema:
    """Reduction of a stored OpenAI-strict schema to Anthropic's supported keyword subset."""

    def test_unsupported_numeric_and_string_constraints_are_stripped(self):
        result = _ensure_anthropic_strict_schema(
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "minLength": 2, "maxLength": 40},
                    "score": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 10,
                        "exclusiveMinimum": 0,
                        "exclusiveMaximum": 11,
                        "multipleOf": 2,
                    },
                },
            }
        )

        assert result["properties"]["name"] == {
            "type": "string",
            "description": "minLength: 2, maxLength: 40",
        }
        assert result["properties"]["score"] == {
            "type": "integer",
            "description": (
                "minimum: 0, maximum: 10, exclusiveMinimum: 0, "
                "exclusiveMaximum: 11, multipleOf: 2"
            ),
        }

    def test_unsupported_array_and_object_cardinality_keywords_are_stripped(self):
        result = _ensure_anthropic_strict_schema(
            {
                "type": "object",
                "minProperties": 1,
                "maxProperties": 3,
                "properties": {
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "maxItems": 5,
                        "uniqueItems": True,
                        "minContains": 1,
                        "maxContains": 2,
                    }
                },
            }
        )

        assert result["properties"]["tags"] == {
            "type": "array",
            "items": {"type": "string"},
            "description": "maxItems: 5, uniqueItems: true, minContains: 1, maxContains: 2",
        }
        assert "minProperties" not in result
        assert "maxProperties" not in result

    def test_not_keyword_is_stripped(self):
        result = _ensure_anthropic_strict_schema(
            {"type": "string", "not": {"const": "forbidden"}}
        )

        assert result == {
            "type": "string",
            "description": 'not: {"const": "forbidden"}',
        }

    def test_one_of_becomes_any_of(self):
        result = _ensure_anthropic_strict_schema(
            {"oneOf": [{"type": "string"}, {"type": "integer"}]}
        )

        assert result == {"anyOf": [{"type": "string"}, {"type": "integer"}]}

    def test_one_of_is_dropped_when_any_of_already_present(self):
        result = _ensure_anthropic_strict_schema(
            {
                "anyOf": [{"type": "string"}],
                "oneOf": [{"type": "integer"}],
            }
        )

        assert result == {"anyOf": [{"type": "string"}]}

    def test_supported_string_format_survives_unsupported_one_dropped(self):
        result = _ensure_anthropic_strict_schema(
            {
                "type": "object",
                "properties": {
                    "when": {"type": "string", "format": "date-time"},
                    "who": {"type": "string", "format": "email"},
                    "colour": {"type": "string", "format": "hex-colour"},
                },
            }
        )

        assert result["properties"]["when"]["format"] == "date-time"
        assert result["properties"]["who"]["format"] == "email"
        assert "format" not in result["properties"]["colour"]

    def test_min_items_above_one_is_clamped(self):
        result = _ensure_anthropic_strict_schema(
            {"type": "array", "items": {"type": "string"}, "minItems": 4}
        )

        assert result["minItems"] == 1

    @pytest.mark.parametrize("min_items", [0, 1])
    def test_min_items_within_range_is_untouched(self, min_items: int):
        result = _ensure_anthropic_strict_schema(
            {"type": "array", "items": {"type": "string"}, "minItems": min_items}
        )

        assert result["minItems"] == min_items

    def test_objects_forbid_extras_and_require_every_property(self):
        result = _ensure_anthropic_strict_schema(
            {
                "type": "object",
                "required": ["score"],
                "properties": {"score": {"type": "integer"}, "reason": {}},
            }
        )

        assert result["additionalProperties"] is False
        assert result["required"] == ["score", "reason"]

    def test_non_object_schema_gains_no_additional_properties(self):
        assert "additionalProperties" not in _ensure_anthropic_strict_schema(
            {"type": "string"}
        )

    def test_rules_apply_inside_nested_objects_and_array_items(self):
        result = _ensure_anthropic_strict_schema(
            {
                "type": "object",
                "properties": {
                    "address": {
                        "type": "object",
                        "properties": {"city": {"type": "string", "minLength": 1}},
                    },
                    "rows": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"n": {"type": "integer", "maximum": 9}},
                        },
                    },
                },
            }
        )

        address = result["properties"]["address"]
        assert address["additionalProperties"] is False
        assert address["properties"]["city"] == {
            "type": "string",
            "description": "minLength: 1",
        }

        items = result["properties"]["rows"]["items"]
        assert items["additionalProperties"] is False
        assert items["required"] == ["n"]
        assert items["properties"]["n"] == {
            "type": "integer",
            "description": "maximum: 9",
        }

    def test_rules_apply_inside_any_of_and_all_of_branches(self):
        result = _ensure_anthropic_strict_schema(
            {
                "anyOf": [
                    {"type": "object", "properties": {"a": {"type": "string"}}},
                ],
                "allOf": [
                    {"type": "object", "properties": {"b": {"type": "string"}}},
                ],
            }
        )

        assert result["anyOf"][0]["additionalProperties"] is False
        assert result["anyOf"][0]["required"] == ["a"]
        assert result["allOf"][0]["additionalProperties"] is False
        assert result["allOf"][0]["required"] == ["b"]

    @pytest.mark.parametrize("keyword", ["$defs", "definitions"])
    def test_rules_apply_inside_definitions(self, keyword: str):
        result = _ensure_anthropic_strict_schema(
            {
                keyword: {
                    "Item": {
                        "type": "object",
                        "properties": {"label": {"type": "string", "maxLength": 3}},
                    }
                },
                "type": "object",
                "properties": {"item": {"$ref": f"#/{keyword}/Item"}},
            }
        )

        item = result[keyword]["Item"]
        assert item["additionalProperties"] is False
        assert item["required"] == ["label"]
        assert item["properties"]["label"] == {
            "type": "string",
            "description": "maxLength: 3",
        }

    def test_input_schema_is_not_mutated(self):
        schema = {
            "type": "object",
            "properties": {"name": {"type": "string", "minLength": 2}},
        }

        _ensure_anthropic_strict_schema(schema)

        assert schema == {
            "type": "object",
            "properties": {"name": {"type": "string", "minLength": 2}},
        }


class TestTransformGoogleVertexRouting:
    """Routing contract for the ``google`` provider (which executes via
    Vertex AI)."""

    def test_text_completion_maps_via_google_mapper(self, db: Session):
        """``google`` text completions reuse the Google mapper and produce a
        ``google-native`` config (param shape is identical to Google's)."""
        kaapi_config = build_kaapi_completion_config(
            provider="google",
            type="text",
            params={"model": "gemini-2.5-pro"},
        )

        native_config, warnings = transform_kaapi_config_to_native(
            session=db, kaapi_config=kaapi_config
        )

        assert native_config.provider == "google-native"
        assert native_config.params["model"] == "gemini-2.5-pro"

    def test_unlisted_language_falls_back_to_auto_detect(self, db: Session):
        kaapi_config = build_kaapi_completion_config(
            provider="google",
            type="tts",
            params={
                "model": "gemini-2.5-flash-preview-tts",
                "language": "xx-YY",  # unsupported
            },
        )

        native_config, warnings = transform_kaapi_config_to_native(
            session=db, kaapi_config=kaapi_config
        )

        assert native_config.provider == "google-native"
        assert "language" not in native_config.params
        assert warnings == [
            "Unsupported language 'xx-YY' for Gemini TTS, using auto-detect"
        ]


class TestTransformGoogleGCPRouting:
    """Routing contract for the ``google-gcp`` provider."""

    def test_text_completion_maps_via_google_mapper(self, db: Session):
        """``google-gcp`` text completions reuse the Google mapper and
        produce a ``google-gcp-native`` config."""
        kaapi_config = build_kaapi_completion_config(
            provider="google-gcp",
            type="text",
            params={"model": "gemini-2.5-pro"},
        )

        native_config, warnings = transform_kaapi_config_to_native(
            session=db, kaapi_config=kaapi_config
        )

        assert native_config.provider == "google-gcp-native"
        assert native_config.type == "text"
        assert native_config.params["model"] == "gemini-2.5-pro"
        assert warnings == []

    def test_stt_completion_maps_via_google_mapper(self, db: Session):
        """``google-gcp`` STT completions reuse the Google mapper and
        produce a ``google-gcp-native`` config."""
        kaapi_config = build_kaapi_completion_config(
            provider="google-gcp",
            type="stt",
            params={"model": "gemini-2.5-pro", "input_language": "hi-IN"},
        )

        native_config, warnings = transform_kaapi_config_to_native(
            session=db, kaapi_config=kaapi_config
        )

        assert native_config.provider == "google-gcp-native"
        assert native_config.type == "stt"
        assert native_config.params["input_language"] == "hi-IN"
        assert warnings == []


class TestBCP47ToElevenlabsLang:
    """Test BCP-47 language code conversion for ElevenLabs."""

    def test_supported_indian_languages(self):
        """Test conversion of supported Indian languages."""
        test_cases = {
            "en-IN": "en",
            "hi-IN": "hi",
            "bn-IN": "bn",
            "ta-IN": "ta",
            "te-IN": "te",
            "mr-IN": "mr",
            "gu-IN": "gu",
            "kn-IN": "kn",
            "ml-IN": "ml",
            "pa-IN": "pa",
        }

        for bcp47, expected in test_cases.items():
            result = bcp47_to_elevenlabs_lang(bcp47)
            assert result == expected

    def test_unsupported_language_returns_none(self):
        """Test that unsupported languages return None."""
        assert bcp47_to_elevenlabs_lang("fr-FR") is None
        assert bcp47_to_elevenlabs_lang("de-DE") is None
        assert bcp47_to_elevenlabs_lang("invalid") is None


class TestVoiceToId:
    """Test voice name to ID conversion for ElevenLabs."""

    def test_supported_voices(self):
        """Test conversion of supported voice names."""
        test_cases = {
            "Sarah": "EXAVITQu4vr4xnSDxMaL",
            "George": "JBFqnCBsd6RMkjVDRZzb",
            "Callum": "N2lVS1w4EtoT3dr4eOWO",
            "Liam": "TX3LPaxmHKxFdv7VOQHJ",
        }

        for voice_name, expected_id in test_cases.items():
            result = voice_to_id(voice_name)
            assert result == expected_id

    def test_unsupported_voice_returns_none(self):
        """Test that unsupported voices return None."""
        assert voice_to_id("InvalidVoice") is None
        assert voice_to_id("UnknownSpeaker") is None


class TestTransformKaapiConfigToNative:
    """Test end-to-end transformation with completion_type parameter."""

    def test_transform_elevenlabs_tts_config(self, db: Session):
        """Test transformation of ElevenLabs TTS config."""
        kaapi_config = build_kaapi_completion_config(
            provider="elevenlabs",
            type="tts",
            params={
                "model": "eleven_v3",  # Updated to match current SUPPORTED_MODELS
                "voice": "Sarah",
                "language": "en-IN",
                "response_format": "mp3",
            },
        )

        result, warnings = transform_kaapi_config_to_native(
            session=db, kaapi_config=kaapi_config
        )

        assert isinstance(result, NativeCompletionConfig)
        assert result.provider == "elevenlabs-native"
        assert result.type == "tts"
        assert result.params["model_id"] == "eleven_v3"  # Updated
        assert result.params["voice_id"] == "EXAVITQu4vr4xnSDxMaL"
        assert result.params["language_code"] == "en"
        assert result.params["output_format"] == "mp3_44100_128"
        assert warnings == []

    def test_transform_elevenlabs_stt_config(self, db: Session):
        """Test transformation of ElevenLabs STT config."""
        kaapi_config = build_kaapi_completion_config(
            provider="elevenlabs",
            type="stt",
            params={
                "model": "scribe_v2",
                "input_language": "hi-IN",
                "temperature": 0.3,
            },
        )

        result, warnings = transform_kaapi_config_to_native(
            session=db, kaapi_config=kaapi_config
        )

        assert isinstance(result, NativeCompletionConfig)
        assert result.provider == "elevenlabs-native"
        assert result.type == "stt"
        assert result.params["model_id"] == "scribe_v2"
        assert result.params["language_code"] == "hi"
        assert result.params["temperature"] == 0.3
        assert warnings == []

    def test_transform_sarvamai_stt_with_saaras_model(self, db: Session):
        """Test transformation of SarvamAI STT with saaras:v3 model."""
        kaapi_config = build_kaapi_completion_config(
            provider="sarvamai",
            type="stt",
            params={
                "model": "saaras:v3",
                "input_language": "hi-IN",
                "output_language": "en-IN",
            },
        )

        result, warnings = transform_kaapi_config_to_native(
            session=db, kaapi_config=kaapi_config
        )

        assert isinstance(result, NativeCompletionConfig)
        assert result.provider == "sarvamai-native"
        assert result.type == "stt"
        assert result.params["model"] == "saaras:v3"
        assert result.params["language_code"] == "hi-IN"
        # mode should be set for saaras:v3
        assert result.params["mode"] == "translate"
        assert warnings == []

    # Removed test_transform_sarvamai_stt_with_saarika_model - model no longer in SUPPORTED_MODELS
    # The mapper logic for saarika (no mode parameter) is already tested in unit tests

    def test_transform_sarvamai_tts_with_voice(self, db: Session):
        """Test transformation of SarvamAI TTS with explicit voice."""
        kaapi_config = build_kaapi_completion_config(
            provider="sarvamai",
            type="tts",
            params={
                "model": "bulbul:v3",
                "language": "hi-IN",
                "voice": "simran",  # Explicitly set Sarvam voice to avoid cross-provider default
            },
        )

        result, warnings = transform_kaapi_config_to_native(
            session=db, kaapi_config=kaapi_config
        )

        assert isinstance(result, NativeCompletionConfig)
        assert result.provider == "sarvamai-native"
        assert result.type == "tts"
        assert result.params["model"] == "bulbul:v3"
        assert result.params["target_language_code"] == "hi-IN"
        assert result.params["speaker"] == "simran"
        assert warnings == []

    def test_transform_google_text_completion(self, db: Session):
        """Text completions route through ``google-aistudio`` (AI Studio)."""
        kaapi_config = build_kaapi_completion_config(
            provider="google-aistudio",
            type="text",
            params={
                "model": "gemini-2.5-pro",
                "temperature": 0.7,
                "reasoning": "high",
            },
        )

        result, warnings = transform_kaapi_config_to_native(
            session=db, kaapi_config=kaapi_config
        )

        assert isinstance(result, NativeCompletionConfig)
        assert result.provider == "google-aistudio-native"
        assert result.type == "text"
        assert result.params["model"] == "gemini-2.5-pro"
        assert "temperature" not in result.params
        assert result.params["reasoning"] == "high"
        assert warnings == []

    def test_transform_google_stt_completion(self, db: Session):
        """Test transformation of Google STT completion."""
        kaapi_config = build_kaapi_completion_config(
            provider="google",
            type="stt",
            params={"model": "gemini-2.5-pro", "instructions": "Transcribe accurately"},
        )

        result, warnings = transform_kaapi_config_to_native(
            session=db, kaapi_config=kaapi_config
        )

        assert isinstance(result, NativeCompletionConfig)
        assert result.provider == "google-native"
        assert result.type == "stt"
        assert result.params["model"] == "gemini-2.5-pro"
        assert result.params["instructions"] == "Transcribe accurately"
        assert warnings == []

    def test_transform_google_tts_completion(self, db: Session):
        """Test transformation of Google TTS completion."""
        kaapi_config = build_kaapi_completion_config(
            provider="google",
            type="tts",
            params={
                "model": "gemini-2.5-flash-preview-tts",  # Updated to TTS model
                "voice": "Kore",  # Updated to supported voice
                "language": "hi-IN",  # Use BCP-47 locale that maps to Gemini lang
            },
        )

        result, warnings = transform_kaapi_config_to_native(
            session=db, kaapi_config=kaapi_config
        )

        assert isinstance(result, NativeCompletionConfig)
        assert result.provider == "google-native"
        assert result.type == "tts"
        assert result.params["model"] == "gemini-2.5-flash-preview-tts"
        assert result.params["voice"] == "Kore"
        assert result.params["language"] == "hi-IN"
        assert result.params["response_format"] == "wav"  # Default
        assert warnings == []

    def test_transform_openai_text_with_knowledge_base_requests_file_search_results(
        self, db: Session
    ):
        kaapi_config = build_kaapi_completion_config(
            provider="openai",
            type="text",
            params={"model": "gpt-4o", "knowledge_base_ids": ["vs_abc123"]},
        )

        result, warnings = transform_kaapi_config_to_native(
            session=db, kaapi_config=kaapi_config, include_file_search_results=True
        )

        assert result.params["tools"][0]["type"] == "file_search"
        assert result.params["include"] == ["file_search_call.results"]

    def test_transform_openai_text_omits_include_by_default(self, db: Session):
        # Default off: production /llm/call traffic must not get the extra payload.
        kaapi_config = build_kaapi_completion_config(
            provider="openai",
            type="text",
            params={"model": "gpt-4o", "knowledge_base_ids": ["vs_abc123"]},
        )

        result, warnings = transform_kaapi_config_to_native(
            session=db, kaapi_config=kaapi_config
        )

        assert result.params["tools"][0]["type"] == "file_search"
        assert "include" not in result.params

    def test_transform_openai_text_without_knowledge_base_omits_include(
        self, db: Session
    ):
        kaapi_config = build_kaapi_completion_config(
            provider="openai",
            type="text",
            params={"model": "gpt-4o"},
        )

        result, warnings = transform_kaapi_config_to_native(
            session=db, kaapi_config=kaapi_config, include_file_search_results=True
        )

        assert "tools" not in result.params
        assert "include" not in result.params


class TestDecisionMapping:
    def test_openai_decision_config_becomes_a_questions_body(self, db: Session):
        kaapi_config = build_decision_config_blob().completion

        native, warnings = transform_kaapi_config_to_native(db, kaapi_config)

        assert warnings == []
        assert native.provider == "openai-native"
        assert native.type == "decision"
        assert native.params == {
            "model": OPENAI_DEFAULT_MODEL,
            "decision_type": "classification",
            "questions": [
                {
                    "type": "choice",
                    "name": "decision",
                    "instructions": "Which label best describes this classroom photo?",
                    "choices": [
                        {
                            "value": "watching video",
                            "description": "Students are watching content on a screen.",
                        },
                        {
                            "value": "students working",
                            "description": "Students are doing a task themselves.",
                        },
                        {
                            "value": "uncertain",
                            "description": "Cannot tell from the photo.",
                        },
                    ],
                }
            ],
        }

    def test_gemini_decision_config_becomes_a_questions_map(self, db: Session):
        kaapi_config = build_decision_config_blob(
            provider="google-aistudio",
            model="gemini-decision-1",
            decision_type="noul",
        ).completion

        native, warnings = transform_kaapi_config_to_native(db, kaapi_config)

        assert warnings == []
        assert native.provider == "google-aistudio-native"
        assert native.type == "decision"
        assert native.params["model"] == "gemini-decision-1"
        assert native.params["decision_type"] == "noul"
        assert native.params["questions"] == {
            "decision": {
                "type": "choice",
                "instructions": "Which label best describes this classroom photo?",
                "criteria": {
                    "yes": "At least one student is clearly visible.",
                    "no": "No students are visible.",
                },
            }
        }

    def test_google_decision_config_maps_to_google_native(self, db: Session):
        kaapi_config = build_decision_config_blob(
            provider="google",
            model="gemini-decision-1",
            decision_type="noul",
        ).completion

        native, warnings = transform_kaapi_config_to_native(db, kaapi_config)

        assert warnings == []
        assert native.provider == "google-native"
        assert native.type == "decision"
        assert native.params["questions"]["decision"]["type"] == "choice"
