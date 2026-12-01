import logging
import uuid
from typing import Any, NotRequired, TypedDict, cast

import openai
from openai import OpenAI
from openai.types.responses.response import Response

from app.models.llm import (
    DecisionCallResponse,
    DecisionLLMResponse,
    NativeCompletionConfig,
    LLMCallResponse,
    QueryParams,
    LLMResponse,
    Usage,
    TextOutput,
    TextContent,
    ImageContent,
    PDFContent,
)
from app.crud.model_config import NATIVE_PROVIDER_SUFFIX
from app.models.llm.constants import DEFAULT_TEXT_MODELS, CompletionType
from app.models.llm.decision import (
    DECISION_IMAGE_DETAIL,
    DecisionContent,
    DecisionOutput,
)
from app.services.llm.providers.base import BaseProvider, ContentPart, MultiModalInput

logger = logging.getLogger(__name__)


class _OpenAIDecisionProbability(TypedDict):
    value: str
    probability: float


class _OpenAIDecisionAnswer(TypedDict):
    type: str
    choice: NotRequired[str]
    confidence: NotRequired[float]
    probabilities: NotRequired[list[_OpenAIDecisionProbability]]


class _OpenAIDecisionUsage(TypedDict, total=False):
    input_tokens: int
    output_tokens: int
    total_tokens: int


class _OpenAIDecisionResponse(TypedDict):
    """JSON body of POST /decisions; only the fields Kaapi reads."""

    answers: list[_OpenAIDecisionAnswer]
    model: NotRequired[str]
    usage: NotRequired[_OpenAIDecisionUsage]


class OpenAIProvider(BaseProvider):
    def __init__(self, client: OpenAI):
        """Initialize OpenAI provider with client.

        Args:
            client: OpenAI client instance
        """
        super().__init__(client)
        self.client = client

    @staticmethod
    def create_client(credentials: dict[str, Any]) -> Any:
        if "api_key" not in credentials:
            raise ValueError("OpenAI credentials not configured for this project.")
        return OpenAI(api_key=credentials["api_key"])

    @staticmethod
    def format_parts(
        parts: list[ContentPart],
    ) -> list[dict]:
        items = []
        for part in parts:
            if isinstance(part, TextContent):
                items.append({"type": "input_text", "text": part.value})

            elif isinstance(part, ImageContent):
                if part.format == "base64":
                    url = f"data:{part.mime_type};base64,{part.value}"
                else:
                    url = part.value
                items.append({"type": "input_image", "image_url": url})

            elif isinstance(part, PDFContent):
                if part.format == "base64":
                    url = f"data:{part.mime_type};base64,{part.value}"
                else:
                    url = part.value
                items.append({"type": "input_file", "file_url": url})

        return items

    def _execute_decision(
        self,
        completion_config: NativeCompletionConfig,
        resolved_input: str | list[ImageContent] | list[PDFContent] | MultiModalInput,
        include_provider_raw_response: bool = False,
    ) -> tuple[LLMCallResponse | None, str | None]:
        """Ask one Decision question; SDK errors bubble up to `execute`."""
        params = completion_config.params
        parts: list[ContentPart]
        if isinstance(resolved_input, MultiModalInput):
            parts = list(resolved_input.parts)
        elif isinstance(resolved_input, list):
            parts = list(resolved_input)
        else:
            text_part: ContentPart = TextContent(value=resolved_input)
            parts = [text_part]
        content = cast(list[dict[str, str]], self.format_parts(parts))
        for item in content:
            if item["type"] == "input_image":
                item["detail"] = DECISION_IMAGE_DETAIL

        # client.decisions arrives in openai 3.x; post() keeps the SDK's auth, retries and typed errors.
        response = cast(
            _OpenAIDecisionResponse,
            self.client.post(
                "/decisions",
                cast_to=object,
                body={
                    "model": params["model"],
                    "input": [{"role": "user", "content": content}],
                    "questions": params["questions"],
                },
            ),
        )
        model = response.get("model") or params["model"]
        answer = response["answers"][0]
        choice = answer.get("choice")
        if answer["type"] == "refusal" or choice is None:
            error_message = (
                "[OPENAI] The model refused to answer the Decision question. Review the "
                "instructions and input; if the issue persists, contact Kaapi."
            )
            logger.warning(
                f"[OpenAIProvider._execute_decision] {error_message} | "
                f"provider={completion_config.provider}, model={model}"
            )
            return None, error_message

        usage = response.get("usage") or {}
        llm_response = DecisionCallResponse(
            response=DecisionLLMResponse(
                provider_response_id=f"openai-decision-{uuid.uuid4().hex}",
                model=model,
                # Client-facing name (openai), not the internal native one.
                provider=completion_config.provider.removesuffix(
                    NATIVE_PROVIDER_SUFFIX
                ),
                output=DecisionOutput(
                    content=DecisionContent(
                        decision_type=params["decision_type"],
                        choice=choice,
                        confidence=answer.get("confidence"),
                        probabilities={
                            p["value"]: p["probability"]
                            for p in answer.get("probabilities", [])
                        },
                    )
                ),
            ),
            usage=Usage(
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
                total_tokens=usage.get("total_tokens", 0),
            ),
        )
        if include_provider_raw_response:
            llm_response.provider_raw_response = cast(dict[str, object], response)

        logger.info(
            f"[OpenAIProvider._execute_decision] Decision answered | "
            f"provider={completion_config.provider}, model={model}, choice={choice}"
        )
        return llm_response, None

    def execute(
        self,
        completion_config: NativeCompletionConfig,
        query: QueryParams,
        resolved_input: str | list[ImageContent] | list[PDFContent] | MultiModalInput,
        include_provider_raw_response: bool = False,
    ) -> tuple[LLMCallResponse | None, str | None]:
        response: Response | None = None
        error_message: str | None = None

        try:
            if completion_config.type == CompletionType.DECISION:
                return self._execute_decision(
                    completion_config=completion_config,
                    resolved_input=resolved_input,
                    include_provider_raw_response=include_provider_raw_response,
                )
            params = {
                **completion_config.params,
            }
            params["model"] = params.get("model") or DEFAULT_TEXT_MODELS["openai"]
            if isinstance(resolved_input, MultiModalInput):
                params["input"] = [
                    {"role": "user", "content": self.format_parts(resolved_input.parts)}
                ]
            elif isinstance(resolved_input, list):
                params["input"] = [
                    {"role": "user", "content": self.format_parts(resolved_input)}
                ]
            else:
                params["input"] = resolved_input

            conversation_cfg = query.conversation

            if conversation_cfg and conversation_cfg.id:
                params["conversation"] = {"id": conversation_cfg.id}

            elif conversation_cfg and conversation_cfg.auto_create:
                conversation = self.client.conversations.create()
                params["conversation"] = {"id": conversation.id}

            else:
                # only accept conversation_id if explicitly provided
                params.pop("conversation", None)

            response = self.client.responses.create(**params)

            conversation_id = (
                response.conversation.id if response.conversation else None
            )

            # Build response
            llm_response = LLMCallResponse(
                response=LLMResponse(
                    provider_response_id=response.id,
                    conversation_id=conversation_id,
                    model=response.model,
                    provider=completion_config.provider,
                    output=TextOutput(content=TextContent(value=response.output_text)),
                ),
                usage=Usage(
                    input_tokens=response.usage.input_tokens,
                    output_tokens=response.usage.output_tokens,
                    total_tokens=response.usage.total_tokens,
                ),
            )

            if include_provider_raw_response:
                llm_response.provider_raw_response = response.model_dump()

            logger.info(
                f"[OpenAIProvider.execute] Successfully generated response | "
                f"request_id={response.id}, provider={completion_config.provider}, model={response.model}"
            )
            return llm_response, None

        except TypeError as e:
            # handle unexpected arguments gracefully
            error_message = f"Invalid or unexpected parameter in Config: {str(e)}"
            return None, error_message

        except openai.RateLimitError as e:
            error_message = (
                f"OpenAI rate limit exceeded (code: {e.status_code}): "
                f"{e.message}. Try again in 1 minute. If issue persists, "
                f"contact Kaapi."
            )
            logger.warning(
                f"[OpenAIProvider.execute] {error_message} | "
                f"provider={completion_config.provider}",
                exc_info=True,
            )
            return None, error_message

        except openai.AuthenticationError as e:
            error_message = (
                f"OpenAI authentication failed (code: {e.status_code}): "
                f"{e.message}. Check your OpenAI API key is valid and has "
                f"not expired."
            )
            logger.warning(
                f"[OpenAIProvider.execute] {error_message} | "
                f"provider={completion_config.provider}",
                exc_info=True,
            )
            return None, error_message

        except openai.NotFoundError as e:
            error_message = (
                f"OpenAI resource not found (code: {e.status_code}): "
                f"{e.message}. Verify the model name and any referenced IDs "
                f"in your config are correct."
            )
            logger.warning(
                f"[OpenAIProvider.execute] {error_message} | "
                f"provider={completion_config.provider}",
                exc_info=True,
            )
            return None, error_message

        except openai.BadRequestError as e:
            error_message = (
                f"OpenAI bad request (code: {e.status_code}): {e.message}. "
                f"Review your config parameters; the request shape may be "
                f"invalid."
            )
            logger.warning(
                f"[OpenAIProvider.execute] {error_message} | "
                f"provider={completion_config.provider}",
                exc_info=True,
            )
            return None, error_message

        except openai.UnprocessableEntityError as e:
            error_message = (
                f"OpenAI unprocessable entity (code: {e.status_code}): "
                f"{e.message}. The model rejected the request payload; "
                f"check input format and limits."
            )
            logger.warning(
                f"[OpenAIProvider.execute] {error_message} | "
                f"provider={completion_config.provider}",
                exc_info=True,
            )
            return None, error_message

        except openai.InternalServerError as e:
            error_message = (
                f"OpenAI server error (code: {e.status_code}): {e.message}. "
                f"This is usually transient — retry in a few seconds. If "
                f"issue persists, contact Kaapi."
            )
            logger.error(
                f"[OpenAIProvider.execute] {error_message} | "
                f"provider={completion_config.provider}",
                exc_info=True,
            )
            return None, error_message

        except openai.APITimeoutError as e:
            error_message = (
                f"OpenAI request timed out: {e}. Retry the request, or try "
                f"with a smaller payload."
            )
            logger.error(
                f"[OpenAIProvider.execute] {error_message} | "
                f"provider={completion_config.provider}",
                exc_info=True,
            )
            return None, error_message

        except openai.OpenAIError as e:
            error_message = f"OpenAI error: {e}. If this persists, contact Kaapi."
            logger.warning(
                f"[OpenAIProvider.execute] {error_message} | "
                f"provider={completion_config.provider}",
                exc_info=True,
            )
            return None, error_message

        except Exception as e:
            error_message = f"Unexpected error: {e}"
            logger.error(
                f"[OpenAIProvider.execute] {error_message} | "
                f"provider={completion_config.provider}",
                exc_info=True,
            )
            return None, error_message
