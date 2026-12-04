import base64

import pytest
from pydantic import ValidationError

from app.models.llm.decision import DecisionLLMParams
from app.models.llm.request import ConfigBlob, DecisionQueryParams, ImageInput
from app.tests.utils.test_data import (
    DECISION_CLASSIFICATION_CHOICES,
    DECISION_NOUL_CHOICES,
)
from app.tests.utils.test_data import OPENAI_DEFAULT_MODEL

PHOTO_URL = "https://example.com/media/classroom-photo.jpg"


def _params(**overrides: object) -> dict[str, object]:
    return {
        "model": OPENAI_DEFAULT_MODEL,
        "decision_type": "classification",
        "instructions": "Which label best describes this photo?",
        "choices": dict(DECISION_CLASSIFICATION_CHOICES),
        **overrides,
    }


def _url_image(url: str = PHOTO_URL, mime_type: str | None = "image/jpeg") -> dict:
    content: dict[str, str] = {"format": "url", "value": url}
    if mime_type is not None:
        content["mime_type"] = mime_type
    return {"type": "image", "content": content}


def _base64_image(size_bytes: int) -> dict:
    # Base64 length that decodes to `size_bytes` bytes.
    return {
        "type": "image",
        "content": {
            "format": "base64",
            "value": "A" * (size_bytes * 4 // 3),
            "mime_type": "image/jpeg",
        },
    }


class TestDecisionLLMParams:
    def test_choices_list_is_stored_as_map(self) -> None:
        params = DecisionLLMParams.model_validate(
            _params(
                choices=[
                    {"value": "indoor", "description": "Inside a classroom."},
                    {"value": "outdoor", "description": "On the playground."},
                ]
            )
        )

        assert params.choices == {
            "indoor": "Inside a classroom.",
            "outdoor": "On the playground.",
        }

    def test_duplicate_label_in_list_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="Duplicate choice 'indoor'"):
            DecisionLLMParams.model_validate(
                _params(
                    choices=[
                        {"value": "indoor", "description": "A"},
                        {"value": "indoor", "description": "B"},
                    ]
                )
            )

    @pytest.mark.parametrize(
        "choices",
        [
            dict(DECISION_NOUL_CHOICES),
            {"cat": "A cat is in the photo.", "dog": "A dog is in the photo."},
        ],
        ids=["yes_no_labels", "any_two_labels"],
    )
    def test_noul_accepts_any_two_labels(self, choices: dict[str, str]) -> None:
        params = DecisionLLMParams.model_validate(
            _params(decision_type="noul", choices=choices)
        )

        assert params.choices == choices

    @pytest.mark.parametrize(
        "choices",
        [
            {"cat": "A cat."},
            {"cat": "A cat.", "dog": "A dog.", "bird": "A bird."},
        ],
        ids=["one_label", "three_labels"],
    )
    def test_noul_needs_exactly_two_choices(self, choices: dict[str, str]) -> None:
        with pytest.raises(ValidationError, match="exactly 2 choices"):
            DecisionLLMParams.model_validate(
                _params(decision_type="noul", choices=choices)
            )

    @pytest.mark.parametrize("count", [1, 21])
    def test_classification_needs_2_to_20_choices(self, count: int) -> None:
        choices = {f"label {i}": "A description." for i in range(count)}

        with pytest.raises(ValidationError, match="2 to 20 choices"):
            DecisionLLMParams.model_validate(_params(choices=choices))

    def test_classification_accepts_20_choices(self) -> None:
        choices = {f"label {i}": "A description." for i in range(20)}

        assert (
            len(DecisionLLMParams.model_validate(_params(choices=choices)).choices)
            == 20
        )

    @pytest.mark.parametrize(
        ("choices", "message"),
        [
            ({"a": "", "b": "B"}, "non-empty label and description"),
            ({" ": "A", "b": "B"}, "non-empty label and description"),
            ({"x" * 101: "A", "b": "B"}, "longer than 100 characters"),
            ({"a": "x" * 501, "b": "B"}, "longer than 500 characters"),
        ],
    )
    def test_choice_label_and_description_limits(
        self, choices: dict[str, str], message: str
    ) -> None:
        with pytest.raises(ValidationError, match=message):
            DecisionLLMParams.model_validate(_params(choices=choices))

    def test_instructions_over_2000_chars_are_rejected(self) -> None:
        with pytest.raises(ValidationError):
            DecisionLLMParams.model_validate(_params(instructions="x" * 2001))

    def test_unknown_param_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="temperature"):
            DecisionLLMParams.model_validate(_params(temperature=0.2))


class TestDecisionConfigBlob:
    def _blob(self, provider: str = "openai", **extra: object) -> dict:
        return {
            "completion": {
                "provider": provider,
                "type": "decision",
                "params": _params(),
            },
            **extra,
        }

    @pytest.mark.parametrize("provider", ["openai", "google-aistudio", "google"])
    def test_supported_providers_are_accepted(self, provider: str) -> None:
        blob = ConfigBlob.model_validate(self._blob(provider))

        assert blob.completion.type == "decision"
        assert blob.completion.provider == provider

    @pytest.mark.parametrize("provider", ["google-gcp", "anthropic"])
    def test_other_kaapi_providers_are_rejected(self, provider: str) -> None:
        with pytest.raises(ValidationError):
            ConfigBlob.model_validate(self._blob(provider))

    @pytest.mark.parametrize(
        "provider", ["openai-native", "google-aistudio-native", "google-native"]
    )
    def test_native_providers_are_rejected(self, provider: str) -> None:
        with pytest.raises(ValidationError, match="not a native one"):
            ConfigBlob.model_validate(self._blob(provider))

    @pytest.mark.parametrize(
        "extra",
        [
            {"input_guardrails": [{"type": "pii_remover", "on_fail": "fix"}]},
            {"output_guardrails": [{"type": "pii_remover", "on_fail": "fix"}]},
            {"prompt_template": {"template": "Photo: {{input}}"}},
        ],
    )
    def test_guardrails_and_prompt_template_are_rejected(self, extra: dict) -> None:
        with pytest.raises(ValidationError):
            ConfigBlob.model_validate(self._blob(**extra))


class TestDecisionQueryParams:
    def test_plain_string_becomes_text_input(self) -> None:
        query = DecisionQueryParams.model_validate(
            {"input": "Twelve students in class."}
        )

        assert query.input.type == "text"
        assert query.input.content.value == "Twelve students in class."

    def test_text_and_images_are_accepted(self) -> None:
        query = DecisionQueryParams.model_validate(
            {
                "input": [
                    {"type": "text", "content": {"format": "text", "value": "Grade 6"}},
                    {"type": "image", "content": [_url_image()["content"]] * 4},
                ]
            }
        )

        assert isinstance(query.input[1], ImageInput)

    @pytest.mark.parametrize(
        ("query_input", "message"),
        [
            (
                {"type": "image", "content": [_url_image()["content"]] * 5},
                "At most 4 images",
            ),
            ("x" * 10_001, "longer than 10000 characters"),
            (_url_image(url="http://example.com/a.jpg"), "https"),
            (_url_image(mime_type=None), "mime_type"),
            (_url_image(mime_type="image/gif"), "image/gif"),
        ],
    )
    def test_input_outside_the_limits_is_rejected(
        self, query_input: object, message: str
    ) -> None:
        with pytest.raises(ValidationError, match=message):
            DecisionQueryParams.model_validate({"input": query_input})

    def test_base64_image_over_5_mb_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            DecisionQueryParams.model_validate(
                {"input": _base64_image(5 * 1024 * 1024 + 1024)}
            )

    def test_base64_image_of_exactly_5_mb_is_accepted(self) -> None:
        value = base64.b64encode(bytes(5 * 1024 * 1024)).decode()

        DecisionQueryParams.model_validate(
            {
                "input": {
                    "type": "image",
                    "content": {
                        "format": "base64",
                        "value": value,
                        "mime_type": "image/jpeg",
                    },
                }
            }
        )

    def test_base64_images_over_10_mb_in_total_are_rejected(self) -> None:
        four_mb = _base64_image(4 * 1024 * 1024)["content"]

        with pytest.raises(ValidationError):
            DecisionQueryParams.model_validate(
                {"input": {"type": "image", "content": [four_mb] * 3}}
            )

    @pytest.mark.parametrize(
        "query_input",
        [
            {
                "type": "audio",
                "content": {
                    "format": "base64",
                    "value": "AAAA",
                    "mime_type": "audio/wav",
                },
            },
            {
                "type": "pdf",
                "content": {"format": "url", "value": "https://example.com/a.pdf"},
            },
        ],
    )
    def test_audio_and_pdf_input_are_rejected(self, query_input: dict) -> None:
        with pytest.raises(ValidationError):
            DecisionQueryParams.model_validate({"input": query_input})

    def test_conversation_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="conversation"):
            DecisionQueryParams.model_validate(
                {"input": "hi", "conversation": {"auto_create": True}}
            )
