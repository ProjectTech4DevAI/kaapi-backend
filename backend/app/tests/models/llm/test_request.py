from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.models.llm.constants import (
    detected_language_tag,
    DEFAULT_ELEVENLABS_STT_MODEL,
    DEFAULT_ELEVENLABS_TTS_MODEL,
    DEFAULT_SARVAM_STT_MODEL,
    DEFAULT_SARVAM_TTS_MODEL,
    DEFAULT_STT_MODEL,
    DEFAULT_TTS_MODEL,
    language_name,
)
from app.models.llm.request import (
    ChainBlock,
    ConfigBlob,
    InlineValidator,
    NativeCompletionConfig,
    QueryParams,
    TextLLMParams,
    Validator,
    build_kaapi_completion_config,
)
from app.services.llm.mappers import kaapi_params_as_dict


class TestKaapiCompletionConfigTemperature:
    """Test temperature handling in KaapiCompletionConfig / kaapi_params_as_dict."""

    def test_temperature_preserved_when_user_provides_it(self) -> None:
        """When user explicitly provides temperature, it should be in params."""
        config = build_kaapi_completion_config(
            provider="openai",
            type="text",
            params={
                "model": "gpt-4o",
                "temperature": 0.7,
            },
        )

        assert config.params.temperature == 0.7
        assert kaapi_params_as_dict(config.params)["temperature"] == 0.7

    def test_temperature_excluded_when_user_does_not_provide_it(self) -> None:
        """When user does not provide temperature, kaapi_params_as_dict should
        strip it even though TextLLMParams has a default of 0.1."""
        config = build_kaapi_completion_config(
            provider="openai",
            type="text",
            params={
                "model": "gpt-4o",
            },
        )

        assert "temperature" not in kaapi_params_as_dict(config.params)

    def test_temperature_zero_preserved_when_explicitly_set(self) -> None:
        """When user explicitly sets temperature to 0.0, it should be preserved."""
        config = build_kaapi_completion_config(
            provider="openai",
            type="text",
            params={
                "model": "gpt-4o",
                "temperature": 0.0,
            },
        )

        assert config.params.temperature == 0.0
        assert kaapi_params_as_dict(config.params)["temperature"] == 0.0

    def test_unset_temperature_survives_json_round_trip(self) -> None:
        """A dump -> revalidate cycle (Celery request_data, persisted config
        blobs) must not bake the temperature default into the wire format,
        or the worker would forward temperature=0.1 the user never set."""
        from app.models.llm.request import ConfigBlob

        blob = ConfigBlob(
            completion=build_kaapi_completion_config(
                provider="openai",
                type="text",
                params={"model": "gpt-4o"},
            )
        )
        dumped = blob.model_dump(mode="json")
        assert "temperature" not in dumped["completion"]["params"]
        assert None not in dumped["completion"]["params"].values()

        round_tripped = ConfigBlob.model_validate(dumped)
        assert "temperature" not in kaapi_params_as_dict(
            round_tripped.completion.params
        )


class TestAudioCompletionProviderDefaults:
    """The params' default model and voice are Gemini's; non-Gemini providers must not receive them."""

    @pytest.mark.parametrize(
        "provider,type_,expected_model",
        [
            ("sarvamai", "stt", DEFAULT_SARVAM_STT_MODEL),
            ("sarvamai", "tts", DEFAULT_SARVAM_TTS_MODEL),
            ("elevenlabs", "stt", DEFAULT_ELEVENLABS_STT_MODEL),
            ("elevenlabs", "tts", DEFAULT_ELEVENLABS_TTS_MODEL),
            ("google", "stt", DEFAULT_STT_MODEL),
            ("google", "tts", DEFAULT_TTS_MODEL),
        ],
    )
    def test_unset_model_uses_provider_default(
        self, provider: str, type_: str, expected_model: str
    ) -> None:
        config = build_kaapi_completion_config(provider=provider, type=type_, params={})
        assert config.params.model == expected_model

    def test_explicit_model_is_kept(self) -> None:
        config = build_kaapi_completion_config(
            provider="sarvamai", type="stt", params={"model": "saarika:v2.5"}
        )
        assert config.params.model == "saarika:v2.5"

    def test_provider_default_survives_blob_round_trip(self) -> None:
        blob = ConfigBlob(
            completion={"provider": "sarvamai", "type": "tts", "params": {}}
        )
        reloaded = ConfigBlob.model_validate(blob.model_dump())
        assert reloaded.completion.params.model == DEFAULT_SARVAM_TTS_MODEL

    def test_unset_voice_is_not_sent(self) -> None:
        config = build_kaapi_completion_config(
            provider="sarvamai", type="tts", params={}
        )
        assert "voice" not in kaapi_params_as_dict(config.params)


class TestTextLLMParamsThinkingLevel:
    @pytest.mark.parametrize("level", ["minimal", "low", "medium", "high"])
    def test_accepts_gemini_thinking_levels(self, level: str) -> None:
        assert TextLLMParams(thinking_level=level).thinking_level == level

    def test_rejects_unknown_thinking_level(self) -> None:
        with pytest.raises(ValidationError):
            TextLLMParams(thinking_level="extreme")


def _blob(input_guardrails: list) -> ConfigBlob:
    return ConfigBlob(
        completion=NativeCompletionConfig(
            provider="openai-native", type="text", params={"model": "gpt-4o"}
        ),
        input_guardrails=input_guardrails,
    )


class TestGuardrailEntryParsing:
    def test_dict_with_config_id_parses_to_validator(self) -> None:
        config_id = uuid4()
        blob = _blob([{"validator_config_id": str(config_id)}])

        (entry,) = blob.input_guardrails or []
        assert isinstance(entry, Validator)
        assert entry.validator_config_id == config_id
        assert entry.is_enabled is True

    def test_dict_with_type_parses_to_inline_and_keeps_extras(self) -> None:
        blob = _blob(
            [
                {
                    "type": "topic_relevance_llm",
                    "on_fail": "fix",
                    "languages": ["en", "hi"],
                }
            ]
        )

        (entry,) = blob.input_guardrails or []
        assert isinstance(entry, InlineValidator)
        assert entry.model_dump() == {
            "type": "topic_relevance_llm",
            "on_fail": "fix",
            "is_enabled": True,
            "languages": ["en", "hi"],
        }

    def test_ref_dict_carrying_type_still_parses_to_validator(self) -> None:
        # InlineValidator allows extras, so without the discriminator a smart
        # union could claim this ref.
        config_id = uuid4()
        blob = _blob([{"validator_config_id": str(config_id), "type": "ban_list"}])

        (entry,) = blob.input_guardrails or []
        assert isinstance(entry, Validator)
        assert entry.model_dump() == {
            "validator_config_id": config_id,
            "is_enabled": True,
        }

    def test_unsupported_inline_type_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            _blob([{"type": "ban_list"}])

    def test_revalidating_parsed_entries_keeps_types(self) -> None:
        parsed = _blob(
            [{"validator_config_id": str(uuid4())}, {"type": "pii_remover"}]
        ).input_guardrails

        rebuilt = _blob(list(parsed or [])).input_guardrails or []

        assert [type(e) for e in rebuilt] == [Validator, InlineValidator]

    def test_is_enabled_false_survives_json_round_trip(self) -> None:
        config_id = uuid4()
        dumped = _blob(
            [
                {"validator_config_id": str(config_id), "is_enabled": False},
                {"type": "pii_remover", "is_enabled": False},
            ]
        ).model_dump(mode="json")

        ref, inline = ConfigBlob.model_validate(dumped).input_guardrails or []

        assert isinstance(ref, Validator)
        assert ref.validator_config_id == config_id
        assert ref.is_enabled is False
        assert isinstance(inline, InlineValidator)
        assert inline.is_enabled is False


class TestQueryParamsEmptyInput:
    @pytest.mark.parametrize(
        "input_value",
        [
            "hello",
            # Blank text may be filled by a prompt_template; execute_llm_call checks it.
            "",
            {"type": "image", "content": {"value": "aGVsbG8="}},
            [{"type": "pdf", "content": [{"value": "aGVsbG8="}]}],
            {"type": "audio", "content": {"value": "aGVsbG8="}},
            [
                {"type": "image", "content": {"value": "aGVsbG8="}},
                {"type": "text", "content": {"value": ""}},
            ],
        ],
    )
    def test_accepts_input_with_content(self, input_value: object) -> None:
        assert QueryParams(input=input_value).input

    @pytest.mark.parametrize(
        ("input_value", "message"),
        [
            ([], "Input must contain at least one item."),
            (
                [{"type": "text", "content": {"value": "  "}}],
                "Text input must not be empty.",
            ),
            (
                {"type": "image", "content": {"value": "  "}},
                "image input value must not be empty.",
            ),
            (
                [{"type": "pdf", "content": [{"value": "aGVsbG8="}, {"value": ""}]}],
                "pdf input value must not be empty.",
            ),
            (
                {"type": "audio", "content": {"value": ""}},
                "audio input value must not be empty.",
            ),
            (
                [{"type": "image", "content": []}],
                "image input must contain at least one file.",
            ),
            (
                {"type": "pdf", "content": []},
                "pdf input must contain at least one file.",
            ),
        ],
    )
    def test_rejects_input_without_content(
        self, input_value: object, message: str
    ) -> None:
        with pytest.raises(ValidationError, match=message):
            QueryParams(input=input_value)


class TestDetectedLanguageTag:
    @pytest.mark.parametrize(
        ("code", "expected"),
        [
            ("hi-IN", "hi-IN"),
            ("hin", "hi-IN"),
            ("eng", "en-IN"),
            ("ory", "od-IN"),
            ("ta", "ta-IN"),
            ("fra", None),
            ("unknown", None),
            ("", None),
            (None, None),
        ],
    )
    def test_maps_supported_codes_and_drops_the_rest(
        self, code: str | None, expected: str | None
    ) -> None:
        assert detected_language_tag(code) == expected


class TestLanguageName:
    def test_known_code(self) -> None:
        assert language_name("hi-IN") == "Hindi"

    def test_code_shared_by_several_aliases_uses_english_name(self) -> None:
        # od-IN is reachable from 'od', 'or', 'odia' and 'oriya'; ISO codes must not win.
        assert language_name("od-IN") == "Odia"

    def test_unknown_code_returned_as_is(self) -> None:
        assert language_name("xx-YY") == "xx-YY"


class TestChainBlockReplyLanguage:
    def _block(self, reply_language: str) -> ChainBlock:
        return ChainBlock.model_validate(
            {
                "config": {"id": str(uuid4()), "version": 1},
                "reply_language": reply_language,
            }
        )

    def test_language_name_normalised_to_bcp47(self) -> None:
        assert self._block("hindi").reply_language == "hi-IN"

    def test_auto_means_no_reply_language(self) -> None:
        assert self._block("auto").reply_language is None
