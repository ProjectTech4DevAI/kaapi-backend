"""Decision completion models: one typed question, one label from a fixed list.

Leaf module: request.py and response.py import it for their unions, so it must
not import from them.
"""

from enum import StrEnum
from typing import Literal, cast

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
YES_NO_CHOICES = frozenset({"yes", "no"})

# Id of the one question sent to the provider; its answer is read back by this id.
DECISION_QUESTION_ID = "decision"
# Provider question type; classification and yes_no are both sent as "choice".
DECISION_QUESTION_TYPE = "choice"
# OpenAI image resolution; fixed in v0.
DECISION_IMAGE_DETAIL = "auto"

# Gemini Decision calls always go through Google AI Studio and its credential.
DecisionProvider = Literal[Provider.OPENAI, Provider.GOOGLE_AISTUDIO]


class DecisionTypeEnum(StrEnum):
    CLASSIFICATION = "classification"
    YES_NO = "yes_no"


class DecisionLLMParams(SQLModel):
    """Params for a Decision config; unknown keys are rejected so a typo fails at save."""

    model_config = {"extra": "forbid"}

    model: str = Field(..., min_length=1, description="Provider Decision model")
    decision_type: DecisionTypeEnum = Field(
        ..., description="classification: your labels; yes_no: labels yes and no"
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

        if self.decision_type == DecisionTypeEnum.YES_NO:
            if frozenset(self.choices) != YES_NO_CHOICES:
                raise ValueError(
                    "A yes_no decision needs exactly the choices 'yes' and 'no'."
                )
        elif not DECISION_MIN_CHOICES <= len(self.choices) <= DECISION_MAX_CHOICES:
            raise ValueError(
                f"A classification decision needs {DECISION_MIN_CHOICES} to {DECISION_MAX_CHOICES} choices."
            )
        return self


class KaapiDecisionCompletionConfig(SQLModel):
    """Kaapi-standardized Decision config; there is no native pass-through for Decision."""

    provider: DecisionProvider = Field(..., description="openai or google-aistudio")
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
