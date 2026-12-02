"""Decision completion models: one typed question, one label from a fixed list.

Leaf module: request.py and response.py import it for their unions, so it must
not import from them.
"""

from enum import StrEnum
from typing import Literal, NotRequired, TypedDict, cast

from pydantic import field_validator, model_validator
from sqlmodel import Field, SQLModel

from app.models.llm.constants import CompletionType, Provider

DECISION_MIN_CHOICES = 2
DECISION_MAX_CHOICES = 20
DECISION_LABEL_MAX_LENGTH = 100
DECISION_DESCRIPTION_MAX_LENGTH = 500
DECISION_INSTRUCTIONS_MAX_LENGTH = 2_000
DECISION_MAX_IMAGES = 4
DECISION_MAX_IMAGE_BYTES = 5 * 1024 * 1024
DECISION_MAX_TOTAL_IMAGE_BYTES = 10 * 1024 * 1024
DECISION_MAX_TEXT_LENGTH = 10_000
DECISION_IMAGE_MIME_TYPES = ("image/jpeg", "image/png", "image/webp")
DECISION_URL_SCHEME = "https://"
NOUL_CHOICE_COUNT = 2

# Id of the one question sent to the provider; its answer is read back by this id.
DECISION_QUESTION_ID = "decision"
# Provider question type; classification and noul are both sent as "choice".
DECISION_QUESTION_TYPE = "choice"
# OpenAI image resolution; fixed in v0.
DECISION_IMAGE_DETAIL = "auto"

# Gemini Decision calls go through the Gemini API client; `google` uses the same client as `google-aistudio`.
DecisionProvider = Literal[Provider.OPENAI, Provider.GOOGLE_AISTUDIO, Provider.GOOGLE]


class DecisionTypeEnum(StrEnum):
    CLASSIFICATION = "classification"
    NOUL = "noul"


class DecisionLLMParams(SQLModel):
    """Params for a Decision config; unknown keys are rejected so a typo fails at save."""

    model_config = {"extra": "forbid"}

    model: str = Field(..., min_length=1, description="Provider Decision model")
    decision_type: DecisionTypeEnum = Field(
        ..., description="classification: 2 to 20 labels; noul: exactly 2 labels"
    )
    instructions: str = Field(
        ...,
        min_length=1,
        max_length=DECISION_INSTRUCTIONS_MAX_LENGTH,
        description="The question the model answers",
    )
    choices: dict[str, str] = Field(
        ...,
        description=(
            "Map of label to description. A list of {value, description} is also "
            "accepted and stored as a map."
        ),
    )

    @field_validator("choices", mode="before")
    @classmethod
    def _choices_list_to_map(cls, value: object) -> object:
        """A list replaces all choices on a partial update; store it as the canonical map."""
        if not isinstance(value, list):
            return value
        choices: dict[str, object] = {}
        for item in cast(list[object], value):
            if not isinstance(item, dict) or "value" not in item:
                raise ValueError(
                    "Each choice must be an object with 'value' and 'description'."
                )
            entry = cast(dict[str, object], item)
            label = str(entry["value"])
            if label in choices:
                raise ValueError(f"Duplicate choice '{label}'.")
            choices[label] = entry.get("description")
        return choices

    @model_validator(mode="after")
    def _validate_choices(self) -> "DecisionLLMParams":
        for label, description in self.choices.items():
            if not label.strip() or not (description or "").strip():
                raise ValueError(
                    "Every choice needs a non-empty label and description."
                )
            if len(label) > DECISION_LABEL_MAX_LENGTH:
                raise ValueError(
                    f"Choice label '{label[:20]}...' is longer than {DECISION_LABEL_MAX_LENGTH} characters."
                )
            if len(description) > DECISION_DESCRIPTION_MAX_LENGTH:
                raise ValueError(
                    f"Description of '{label}' is longer than {DECISION_DESCRIPTION_MAX_LENGTH} characters."
                )

        if self.decision_type == DecisionTypeEnum.NOUL:
            if len(self.choices) != NOUL_CHOICE_COUNT:
                raise ValueError(
                    f"A noul decision needs exactly {NOUL_CHOICE_COUNT} choices."
                )
        elif not DECISION_MIN_CHOICES <= len(self.choices) <= DECISION_MAX_CHOICES:
            raise ValueError(
                f"A classification decision needs {DECISION_MIN_CHOICES} to {DECISION_MAX_CHOICES} choices."
            )
        return self


class KaapiDecisionCompletionConfig(SQLModel):
    """Kaapi-standardized Decision config; there is no native pass-through for Decision."""

    provider: DecisionProvider = Field(
        ..., description="openai, google-aistudio or google"
    )
    type: Literal[CompletionType.DECISION] = Field(
        ..., description="Completion config type"
    )
    params: DecisionLLMParams = Field(..., description="Decision params")


class DecisionContent(SQLModel):
    decision_type: DecisionTypeEnum
    choice: str = Field(
        ..., description="The chosen label, one of the config's choices"
    )
    confidence: float | None = Field(
        default=None,
        description="Provider's calibrated confidence in the choice; can differ from its probability",
    )
    probabilities: dict[str, float] = Field(
        default_factory=dict, description="Probability of every label"
    )


class DecisionOutput(SQLModel):
    type: Literal["decision"] = "decision"
    content: DecisionContent


# Raw provider /decisions response bodies, typed for the fields Kaapi reads.
class OpenAIDecisionProbability(TypedDict):
    value: str
    probability: float


class OpenAIDecisionAnswer(TypedDict):
    type: str
    choice: NotRequired[str]
    confidence: NotRequired[float]
    probabilities: NotRequired[list[OpenAIDecisionProbability]]


class OpenAIDecisionUsage(TypedDict, total=False):
    input_tokens: int
    output_tokens: int
    total_tokens: int


class OpenAIDecisionResponse(TypedDict):
    """OpenAI POST /decisions JSON body; only the fields Kaapi reads."""

    answers: list[OpenAIDecisionAnswer]
    model: NotRequired[str]
    usage: NotRequired[OpenAIDecisionUsage]


class GeminiDecisionAnswer(TypedDict):
    choice: str
    confidence: NotRequired[float]
    probabilities: NotRequired[dict[str, float]]


class GeminiPromptFeedback(TypedDict, total=False):
    block_reason: str
    block_reason_message: str


class GeminiDecisionUsage(TypedDict, total=False):
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int


class GeminiDecisionResponse(TypedDict):
    """Gemini POST /v1beta/decisions JSON body; only the fields Kaapi reads."""

    answers: NotRequired[dict[str, GeminiDecisionAnswer]]
    prompt_feedback: NotRequired[GeminiPromptFeedback]
    usage: NotRequired[GeminiDecisionUsage]
