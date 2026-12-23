"""BATCH API-client staged pipeline: stage build/submit, verdict parsing, advance.

One config -> one execution -> an ordered series of provider batches:
all GATE pre-filters first (config order), then all PASS-THROUGH pre-filters,
then the assessment stage. Runtime state lives entirely in the execution bag
(``AssessmentRun.execution``); no dedicated columns.

Conditional forwarding:
  - a GATE stage runs on every row; rows whose verdict fails are marked
    ``gate_passed=False`` but still flow through the remaining pass-through stages
    so their metadata is complete.
  - a PASS-THROUGH stage runs on every row and never changes ``gate_passed``.
  - the assessment stage batches ONLY gate-passed rows; gate-failed rows get
    ``response=null`` in the result, carrying their pre-filter verdicts.
"""

import json
import logging
import re
from enum import StrEnum
from functools import partial
from typing import Any, cast
from uuid import UUID

from fastapi import HTTPException
from sqlmodel import Session, col, select

from app.core.batch import (
    BATCH_KEY,
    AnthropicBatchProvider,
    BatchJobState,
    GeminiBatchProvider,
    GoogleGCPBatchProvider,
    MessageBatchStatus,
    OpenAIBatchProvider,
    extract_text_from_response_dict,
    poll_batch_status,
    process_completed_batch,
    start_batch_job,
)
from app.core.batch.base import BatchProvider, BatchSubmissionRejectedError
from app.core.batch.client import GeminiClient
from app.core.config import settings
from app.core.db import engine
from app.crud.assessment import api
from app.crud.assessment.batch import (
    build_anthropic_jsonl,
    build_google_jsonl,
    build_openai_jsonl,
)
from app.crud.credentials import get_provider_credential
from app.crud.job import get_batch_job, update_batch_job
from app.models.assessment import (
    Assessment,
    AssessmentAttachment,
    AssessmentRun,
    AssessmentStatus,
    BatchInput,
    BatchRunState,
    ParsedResult,
    StageStatus,
    Verdict,
)
from app.models.batch_job import BatchJob, BatchJobType, BatchJobUpdate
from app.models.config.assessment_blob import (
    ATTACHMENT_COLUMN_TYPES,
    AssessmentCompletionConfig,
    AssessmentConfigBlob,
    TopicRelevanceFilter,
)
from app.models.llm.constants import DEFAULT_ASSESSMENT_BATCH_MAX_TOKENS
from app.services.llm.mappers import (
    map_kaapi_to_anthropic_params,
    map_kaapi_to_google_params,
    map_kaapi_to_openai_params,
)
from app.services.assessment.api.provider_errors import (
    describe_exception,
    error_from_payload,
    format_provider_error,
    job_failure_reason,
    join_reasons,
    row_error,
)
from app.services.assessment.utils.attachments import rewrite_gcs_attachment_urls
from app.services.assessment.validators import normalize_llm_text, stage_batch_prefix
from app.services.llm.providers.registry import LLMProvider
from app.utils import (
    get_anthropic_client,
    get_openai_client,
)

logger = logging.getLogger(__name__)


def _google_gcp_credential(
    *, session: Session, organization_id: int, project_id: int
) -> dict[str, Any]:
    """Vertex needs the SA key + bucket; a missing credential is client-fixable."""
    cred = get_provider_credential(
        session=session,
        provider=LLMProvider.GOOGLE_GCP,
        project_id=project_id,
        org_id=organization_id,
    )
    if not isinstance(cred, dict):
        raise HTTPException(
            status_code=404,
            detail="google-gcp credentials not configured for this project",
        )
    return cred


# Re-poll cadence for a stage's provider batch, mirroring the assessment cron interval.
POLL_COUNTDOWN_SECONDS = settings.CRON_INTERVAL_MINUTES * 60

# Row error when a provider batch returns neither an output nor an error line for a row.
MISSING_RESULT_ERROR = "No result returned by the provider"


class PipelineStage(StrEnum):
    """Stage names of the API-client pipeline; they key the config, the run state and the result."""

    TOPIC_RELEVANCE = "topic_relevance"
    ASSESSMENT = "assessment"


class StageKind(StrEnum):
    GATE = "GATE"
    PASS_THROUGH = "PASS_THROUGH"
    ASSESSMENT = "ASSESSMENT"


# Structured-output schema injected into every pre-filter stage's completion; the
# verdict parser reads ``verdict``. Both keys are required because provider strict
# JSON mode (OpenAI) rejects optional properties — ``reasoning`` may be empty.
PREFILTER_VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "boolean"},
        "reasoning": {"type": "string"},
    },
    "required": ["verdict", "reasoning"],
}

_PREFILTER_INSTRUCTION = (
    "You are a pre-filter gate. Judge the item against the criteria in the prompt. "
    "Return verdict=true if it satisfies the criteria, else verdict=false, with brief "
    "reasoning."
)

_SUCCESS_STATUSES = {
    "completed",
    BatchJobState.SUCCEEDED.value,
    MessageBatchStatus.ENDED.value,
}
_FAILED_STATUSES = {
    "failed",
    "expired",
    "cancelled",
    BatchJobState.FAILED.value,
    BatchJobState.CANCELLED.value,
    BatchJobState.EXPIRED.value,
}

_SUPPORTED_PROVIDERS = {
    LLMProvider.OPENAI,
    LLMProvider.GOOGLE,
    LLMProvider.GOOGLE_AISTUDIO,
    LLMProvider.GOOGLE_GCP,
    LLMProvider.ANTHROPIC,
}


def is_supported_provider(provider_name: str) -> bool:
    return provider_name in _SUPPORTED_PROVIDERS


def build_pipeline(blob: AssessmentConfigBlob) -> list[dict[str, str]]:
    """Ordered stages the config declares: GATE pre-filters, PASS-THROUGH pre-filters, assessment."""
    pre_filter_stages: list[tuple[PipelineStage, TopicRelevanceFilter]] = []
    if blob.pre_filters is not None and blob.pre_filters.topic_relevance is not None:
        pre_filter_stages.append(
            (PipelineStage.TOPIC_RELEVANCE, blob.pre_filters.topic_relevance)
        )

    gates = [
        {"stage": stage.value, "kind": StageKind.GATE.value}
        for stage, pre_filter in pre_filter_stages
        if pre_filter.stop_on_fail
    ]
    passthrough = [
        {"stage": stage.value, "kind": StageKind.PASS_THROUGH.value}
        for stage, pre_filter in pre_filter_stages
        if not pre_filter.stop_on_fail
    ]
    assessment = (
        [{"stage": PipelineStage.ASSESSMENT.value, "kind": StageKind.ASSESSMENT.value}]
        if blob.assessment is not None
        else []
    )
    return [*gates, *passthrough, *assessment]


def next_stage(pipeline: list[dict[str, str]], current: str) -> str | None:
    stages = [s["stage"] for s in pipeline]
    idx = stages.index(current)
    return stages[idx + 1] if idx + 1 < len(stages) else None


def _stage_kind(pipeline: list[dict[str, str]], stage: str) -> str:
    for entry in pipeline:
        if entry["stage"] == stage:
            return entry["kind"]
    raise ValueError(f"[_stage_kind] Stage {stage} not in pipeline")


def column_kinds(
    columns: list[str], input_columns: dict[str, Any]
) -> tuple[list[str], list[AssessmentAttachment]]:
    """Split columns into text names and attachment specs per the config's ``input_schema``.

    A column typed image/pdf/video/audio is an attachment (url-format only); anything else is text.
    """
    text_columns: list[str] = []
    attachments: list[AssessmentAttachment] = []
    for column in columns:
        spec = input_columns.get(column) or {}
        col_type = spec.get("type", "text")
        if col_type in ATTACHMENT_COLUMN_TYPES:
            if (spec.get("format") or "url") != "url":
                raise ValueError(
                    f"BATCH attachment column '{column}' must be url-format; base64 is "
                    f"not supported for batch submission."
                )
            attachments.append(
                AssessmentAttachment(column=column, type=col_type, format="url")
            )
        else:
            text_columns.append(column)
    return text_columns, attachments


def build_rows(
    batch_input: BatchInput,
    input_columns: dict[str, Any] | None = None,
) -> tuple[list[dict[str, str]], list[str], list[AssessmentAttachment]]:
    """Normalise submissions to string cells over the union of row and schema columns.

    Submit-time only; the batch task streams the stored rows instead. A column a row omits
    (non-strict) is filled with "".
    """
    submissions = batch_input.data or []
    input_columns = input_columns or {}
    columns = list(
        dict.fromkeys([*(key for sub in submissions for key in sub), *input_columns])
    )
    text_columns, attachments = column_kinds(columns, input_columns)
    rows = [{col: str(sub.get(col, "")) for col in columns} for sub in submissions]
    return rows, text_columns, attachments


def stage_prompt(blob: AssessmentConfigBlob, stage: str) -> str | None:
    """Per-row prompt template for a stage, sourced from the config's ``submission``.

    The assessment carries a mandatory ``submission``; a pre-filter may carry its own
    optional one (None when it declares none — its criteria then live entirely in
    params.instructions with the item's columns + attachments as the user content).
    """
    if stage == PipelineStage.ASSESSMENT:
        return _assessment_config(blob).params["submission"]
    return cast(
        "str | None", _prefilter_for_stage(blob, stage).params.get("submission")
    )


def _assessment_config(blob: AssessmentConfigBlob) -> AssessmentCompletionConfig:
    """The assessment block; the pipeline carries an assessment stage only when it exists."""
    if blob.assessment is None:
        raise ValueError("[_assessment_config] Config has no assessment block")
    return blob.assessment


def _prefilter_for_stage(
    blob: AssessmentConfigBlob, stage: str
) -> TopicRelevanceFilter:
    """The pre-filter config object for a pre-filter stage (topic_relevance)."""
    pre = blob.pre_filters
    if pre is not None:
        if stage == PipelineStage.TOPIC_RELEVANCE and pre.topic_relevance is not None:
            return pre.topic_relevance
    raise ValueError(
        f"[_prefilter_for_stage] No pre-filter configured for stage {stage}"
    )


def stage_params(blob: AssessmentConfigBlob, stage: str) -> dict[str, Any]:
    """Kaapi params for a stage: the assessment uses its own params + output schema; each
    pre-filter uses ITS own params (criteria in params.instructions), with the verdict
    schema + gate directive layered on.
    """
    if stage == PipelineStage.ASSESSMENT:
        params = dict(_assessment_config(blob).params)
        json_schema = params.pop("json_output_schema", None)
        # submission is a prompt concern, not a provider param.
        params.pop("submission", None)
        if json_schema is not None:
            params["output_schema"] = json_schema  # provider param name
        # Normalised here, not in the mapper, so only this path's prompts are rewritten.
        params["instructions"] = normalize_llm_text(params.get("instructions") or "")
        return params

    pre_filter = _prefilter_for_stage(blob, stage)
    params = dict(pre_filter.params)
    params.pop("submission", None)  # prompt template, not a provider param
    params["output_schema"] = PREFILTER_VERDICT_SCHEMA
    # The config's criteria (mandatory params.instructions) is the system prompt;
    # append the gate directive so the model returns the verdict+reasoning contract.
    criteria = normalize_llm_text(params.get("instructions") or "")
    params["instructions"] = f"{criteria}\n\n{_PREFILTER_INSTRUCTION}"
    return params


def stage_provider_model(blob: AssessmentConfigBlob, stage: str) -> tuple[str, str]:
    """Provider + model for a stage: each pre-filter uses its own; assessment uses the config's."""
    if stage == PipelineStage.TOPIC_RELEVANCE:
        pre_filter = _prefilter_for_stage(blob, stage)
        return pre_filter.provider, pre_filter.params["model"]
    assessment = _assessment_config(blob)
    return assessment.provider, assessment.params["model"]


def build_stage_requests(
    *,
    session: Session,
    provider_name: str,
    rows: list[dict[str, str]],
    text_columns: list[str],
    attachments: list[AssessmentAttachment],
    prompt: str | None,
    params: dict[str, Any],
    organization_id: int,
    project_id: int,
    row_indices: list[int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Provider-wire request per row plus the mapped provider params.

    Shared by batch submission and RESPONSE, so both send identical requests.
    """
    # Resolve gs:// attachments to provider-reachable URLs before building the requests.
    rows = rewrite_gcs_attachment_urls(
        session=session,
        rows=rows,
        attachments=attachments,
        llm_provider=provider_name,
        project_id=project_id,
        organization_id=organization_id,
    )
    if provider_name == LLMProvider.OPENAI:
        mapped, _ = map_kaapi_to_openai_params(session=session, kaapi_params=params)
        builder = build_openai_jsonl
    elif provider_name in (
        LLMProvider.GOOGLE,
        LLMProvider.GOOGLE_AISTUDIO,
        LLMProvider.GOOGLE_GCP,
    ):
        mapped, _ = map_kaapi_to_google_params(params)
        builder = partial(
            build_google_jsonl, vertex=provider_name == LLMProvider.GOOGLE_GCP
        )
    elif provider_name == LLMProvider.ANTHROPIC:
        mapped, _ = map_kaapi_to_anthropic_params(params)
        builder = build_anthropic_jsonl
    else:
        raise ValueError(f"[build_stage_requests] Unsupported provider {provider_name}")
    return builder(rows, text_columns, attachments, prompt, mapped, row_indices), mapped


def _submit_provider_batch(
    *,
    session: Session,
    provider_name: str,
    model: str,
    rows: list[dict[str, str]],
    text_columns: list[str],
    attachments: list[AssessmentAttachment],
    prompt: str | None,
    params: dict[str, Any],
    row_indices: list[int],
    organization_id: int,
    project_id: int,
    description: str,
) -> BatchJob:
    """Build provider JSONL and submit it via the shared batch infra."""
    jsonl, mapped = build_stage_requests(
        session=session,
        provider_name=provider_name,
        rows=rows,
        text_columns=text_columns,
        attachments=attachments,
        prompt=prompt,
        params=params,
        row_indices=row_indices,
        organization_id=organization_id,
        project_id=project_id,
    )

    if provider_name == LLMProvider.OPENAI:
        provider: BatchProvider = OpenAIBatchProvider(
            client=get_openai_client(
                session=session, org_id=organization_id, project_id=project_id
            )
        )
        config = {
            "endpoint": "/v1/responses",
            "description": description,
            "completion_window": "24h",
        }
    elif provider_name in (
        LLMProvider.GOOGLE,
        LLMProvider.GOOGLE_AISTUDIO,
        LLMProvider.GOOGLE_GCP,
    ):
        if provider_name == LLMProvider.GOOGLE_GCP:
            cred = _google_gcp_credential(
                session=session,
                organization_id=organization_id,
                project_id=project_id,
            )
            provider = GoogleGCPBatchProvider.from_credentials(cred, model=model)
            config = {"display_name": description}  # Vertex uses a bare model id
        else:
            gemini = GeminiClient.from_credentials(
                session=session, org_id=organization_id, project_id=project_id
            )
            provider = GeminiBatchProvider(
                client=gemini.client, model=f"models/{model}"
            )
            config = {"display_name": description, "model": f"models/{model}"}

    elif provider_name == LLMProvider.ANTHROPIC:
        provider = AnthropicBatchProvider(
            client=get_anthropic_client(
                session=session, org_id=organization_id, project_id=project_id
            )
        )
        config = {
            "model": mapped.get("model"),
            "max_tokens": mapped.get("max_tokens")
            or DEFAULT_ASSESSMENT_BATCH_MAX_TOKENS,
        }
    else:
        raise ValueError(
            f"[_submit_provider_batch] Unsupported provider {provider_name}"
        )

    if not jsonl:
        raise ValueError(
            f"[_submit_provider_batch] No batch rows built for stage description={description}"
        )

    return start_batch_job(
        session=session,
        provider=provider,
        provider_name=provider_name,
        job_type=BatchJobType.ASSESSMENT,
        organization_id=organization_id,
        project_id=project_id,
        jsonl_data=jsonl,
        config=config,
    )


def _build_batch_provider(
    *, session: Session, provider_name: str, organization_id: int, project_id: int
) -> BatchProvider:
    if provider_name == LLMProvider.OPENAI:
        return OpenAIBatchProvider(
            client=get_openai_client(
                session=session, org_id=organization_id, project_id=project_id
            )
        )
    if provider_name in (
        LLMProvider.GOOGLE,
        LLMProvider.GOOGLE_AISTUDIO,
        LLMProvider.GOOGLE_GCP,
    ):
        if provider_name == LLMProvider.GOOGLE_GCP:
            cred = _google_gcp_credential(
                session=session,
                organization_id=organization_id,
                project_id=project_id,
            )
            return GoogleGCPBatchProvider.from_credentials(cred)
        gemini = GeminiClient.from_credentials(
            session=session, org_id=organization_id, project_id=project_id
        )
        return GeminiBatchProvider(client=gemini.client)
    if provider_name == LLMProvider.ANTHROPIC:
        return AnthropicBatchProvider(
            client=get_anthropic_client(
                session=session, org_id=organization_id, project_id=project_id
            )
        )
    raise ValueError(f"[_build_batch_provider] Unsupported provider {provider_name}")


def _row_index(row_id: Any) -> int | None:
    key = str(row_id or "")
    prefix, _, suffix = key.partition("_")
    if prefix != "row":
        return None
    try:
        return int(suffix)
    except ValueError:
        return None


def _empty_output_error(provider_name: str, response: dict[str, Any]) -> str:
    """Why a successful response carried no text, from the provider's own stop fields."""
    reason: str | None = None
    if provider_name == LLMProvider.OPENAI:
        refusal = next(
            (
                c.get("refusal")
                for item in response.get("output") or []
                if isinstance(item, dict)
                for c in item.get("content") or []
                if isinstance(c, dict) and c.get("type") == "refusal"
            ),
            None,
        )
        details = response.get("incomplete_details") or {}
        reason = (
            f"refusal: {refusal}"
            if refusal
            else details.get("reason") or response.get("status")
        )
    elif provider_name == LLMProvider.ANTHROPIC:
        reason = response.get("stop_reason")
    else:
        feedback = (
            response.get("promptFeedback") or response.get("prompt_feedback") or {}
        )
        candidate = (response.get("candidates") or [{}])[0]
        reason = (
            feedback.get("blockReason")
            or feedback.get("block_reason")
            or candidate.get("finishReason")
            or candidate.get("finish_reason")
        )
    return format_provider_error(
        provider_name,
        code="empty_output",
        message=f"the model returned no text (stop reason: {reason or 'not given'})",
    )


def _openai_output_text(output: Any) -> str:
    if isinstance(output, str):
        return output
    chunks: list[str] = []
    if isinstance(output, list):
        for item in output:
            if isinstance(item, dict) and item.get("type") == "message":
                for content in item.get("content", []):
                    if (
                        isinstance(content, dict)
                        and content.get("type") == "output_text"
                        and isinstance(content.get("text"), str)
                    ):
                        chunks.append(content["text"])
    return "".join(chunks)


def parse_one(result: dict[str, Any], provider_name: str) -> ParsedResult:
    error = result.get("error_raw") or result.get("error")
    if error:
        return {
            "output": None,
            "error": row_error(provider_name, error),
            "usage": None,
            "response_id": None,
        }

    if provider_name == LLMProvider.OPENAI:
        response = result.get("response") or {}
        status = response.get("status_code")
        body = response.get("body") or {}
        if status and status >= 400:
            body_error = body.get("error") or {
                "code": status,
                "message": f"HTTP {status}",
            }
            return {
                "output": None,
                "error": error_from_payload(
                    LLMProvider.OPENAI,
                    {**body_error, "request_id": response.get("request_id")},
                ),
                "usage": None,
                "response_id": body.get("id"),
            }
        text = body.get("output_text") or _openai_output_text(body.get("output"))
        if not text and isinstance(body.get("error"), dict):
            return {
                "output": None,
                "error": error_from_payload(
                    LLMProvider.OPENAI,
                    {**body["error"], "request_id": response.get("request_id")},
                ),
                "usage": body.get("usage"),
                "response_id": body.get("id"),
            }
        return {
            "output": text or None,
            "error": None if text else _empty_output_error(provider_name, body),
            "usage": body.get("usage"),
            "response_id": body.get("id"),
        }

    if provider_name == LLMProvider.ANTHROPIC:
        response = result.get("response") or {}
        text = "".join(
            block.get("text", "")
            for block in response.get("content", [])
            if block.get("type") == "text"
        )
        return {
            "output": text or None,
            "error": None if text else _empty_output_error(provider_name, response),
            "usage": response.get("usage"),
            "response_id": response.get("id"),
        }

    if provider_name in (
        LLMProvider.GOOGLE,
        LLMProvider.GOOGLE_AISTUDIO,
        LLMProvider.GOOGLE_GCP,
    ):
        response = result.get("response")
        text = extract_text_from_response_dict(response) if response else None
        return {
            "output": text or None,
            "error": None
            if text
            else _empty_output_error(provider_name, response or {}),
            "usage": None,
            "response_id": None,
        }

    return {
        "output": None,
        "error": f"Unknown provider {provider_name}",
        "usage": None,
        "response_id": None,
    }


def parse_batch_results(
    raw_results: list[dict[str, Any]], provider_name: str
) -> dict[int, ParsedResult]:
    """Raw provider results -> {row_index: {output, error, usage, response_id}}."""
    parsed: dict[int, ParsedResult] = {}
    for result in raw_results:
        idx = _row_index(result.get(BATCH_KEY) or result.get("key"))
        if idx is None:
            continue
        parsed[idx] = parse_one(result, provider_name)
    return parsed


def parse_verdict(output: str | None) -> Verdict:
    """Read a pre-filter verdict. Unparseable output fails open (verdict=True)."""
    if not output:
        return {"verdict": True, "reasoning": ""}
    try:
        data = json.loads(output)
        return {
            "verdict": bool(data.get("verdict", True)),
            "reasoning": str(data.get("reasoning", "")),
        }
    except (json.JSONDecodeError, TypeError, AttributeError):
        logger.warning(
            "[parse_verdict] Unparseable verdict, failing open | output_len=%s",
            len(output),
        )
        return {"verdict": True, "reasoning": ""}


def _record_stage(
    bag: BatchRunState, stage: str, kind: str, parsed: dict[int, ParsedResult]
) -> None:
    """Fold a completed stage's parsed results into the bag per its kind."""
    if kind == StageKind.ASSESSMENT:
        return  # assessment outputs are read from object store at result time

    verdicts: dict[str, Verdict] = {}
    passed_count = 0
    for idx, out in parsed.items():
        verdict = parse_verdict(out.get("output"))
        verdicts[str(idx)] = verdict
        if verdict["verdict"]:
            passed_count += 1
        elif kind == StageKind.GATE:
            bag["gate_passed"][idx] = False

    bag.setdefault("verdicts", {})[stage] = verdicts
    bag.setdefault("counters", {})[stage] = {
        "total": len(parsed),
        "passed": passed_count,
        "rejected": len(parsed) - passed_count,
    }


def _row_subset(bag: BatchRunState, stage: str, kind: str, total: int) -> list[int]:
    if kind == StageKind.ASSESSMENT:
        return [i for i in range(total) if bag["gate_passed"][i]]
    return list(range(total))


def _submit_stage(
    *,
    session: Session,
    execution: AssessmentRun,
    assessment: Assessment,
    blob: AssessmentConfigBlob,
    bag: BatchRunState,
    stage: str,
    organization_id: int,
    project_id: int,
) -> bool:
    """Build + submit the current stage's batch on its row subset. Returns success.

    A stage already in flight is reported as submitted (no second provider batch): the
    in-memory bag can predate a concurrent task's write, so the row is re-read here.
    Rows are streamed from storage once per stage submit; only this stage's subset is held.
    """
    session.refresh(execution)
    persisted = cast(BatchRunState, execution.execution or {})
    in_flight_batch_id = (persisted.get("stage_batches") or {}).get(stage)
    if (
        in_flight_batch_id is not None
        and persisted.get("stage_status") == StageStatus.PROCESSING.value
    ):
        # Deliberately leaves `bag` unpersisted: the stored state is the fresher one.
        logger.warning(
            "[_submit_stage] Stage already submitted, skipping duplicate | "
            "execution_id=%s | stage=%s | batch_job=%s",
            execution.id,
            stage,
            in_flight_batch_id,
        )
        return True

    from app.services.assessment.api.submission_store import open_submission_rows

    kind = _stage_kind(bag["pipeline"], stage)
    input_columns = blob.input_columns()
    text_columns, attachments = column_kinds(list(input_columns), input_columns)
    subset = _row_subset(bag, stage, kind, execution.total_items)

    if not subset:
        # No rows left for this stage (everything gated out upstream). Persist the
        # empty counters and return False so the caller advances/finalizes instead of
        # re-submitting a PENDING stage forever.
        logger.info(
            "[_submit_stage] Empty subset, skipping | execution_id=%s | stage=%s",
            execution.id,
            stage,
        )
        bag.setdefault("counters", {})[stage] = {"total": 0, "passed": 0, "rejected": 0}
        api.save_execution_state(session=session, execution=execution, state=bag)
        return False

    wanted = set(subset)
    with open_submission_rows(session=session, assessment=assessment) as stream:
        rows = [row for idx, row in enumerate(stream) if idx in wanted]

    provider_name, model = stage_provider_model(blob, stage)
    batch_job = _submit_provider_batch(
        session=session,
        provider_name=provider_name,
        model=model,
        rows=rows,
        text_columns=text_columns,
        attachments=attachments,
        prompt=stage_prompt(blob, stage),
        params=stage_params(blob, stage),
        row_indices=subset,
        organization_id=organization_id,
        project_id=project_id,
        description=f"assessment-{execution.id}-{stage}",
    )

    bag["stage"] = stage
    bag["stage_status"] = StageStatus.PROCESSING.value
    bag.setdefault("stage_batches", {})[stage] = batch_job.id
    api.set_execution_batch_job(
        session=session, execution=execution, batch_job_id=batch_job.id
    )
    api.save_execution_state(session=session, execution=execution, state=bag)
    logger.info(
        "[_submit_stage] Submitted | execution_id=%s | stage=%s | batch_job=%s | rows=%s",
        execution.id,
        stage,
        batch_job.id,
        len(subset),
    )
    return True


def error_file_entries(provider: BatchProvider, file_id: str) -> list[dict[str, Any]]:
    """Parsed lines of a provider error file (OpenAI only); an unparseable line is skipped."""
    entries: list[dict[str, Any]] = []
    for line in provider.download_file(file_id).splitlines():
        if not line.strip():
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            logger.warning(
                "[error_file_entries] Unparseable line skipped | file_id=%s", file_id
            )
    return entries


def _fetch_failed_rows(
    provider: BatchProvider, batch_job: BatchJob
) -> list[dict[str, Any]] | None:
    """Per-row results of a failed batch; None when nothing was readable."""
    rows: list[dict[str, Any]] = []
    reads = (
        (batch_job.provider_output_file_id, provider.download_batch_results),
        (
            batch_job.provider_error_file_id,
            lambda file_id: error_file_entries(provider, file_id),
        ),
    )
    for file_id, read in reads:
        if not file_id:
            continue
        try:
            rows.extend(read(file_id))
        except Exception:
            logger.warning(
                "[_fetch_failed_rows] Provider results unreadable | batch_job_id=%s | file_id=%s",
                batch_job.id,
                file_id,
                exc_info=True,
            )
    return rows or None


_REQUEST_ID = re.compile(r" \(request_id=[^)]*\)")


def summarize_row_errors(stage: str, errors: dict[str, str], total: int) -> str:
    """Run-level message: each distinct row error once, with how many rows hit it."""
    counts: dict[str, int] = {}
    for error in errors.values():
        # Request ids differ per row; the rows' own errors keep them.
        reason = _REQUEST_ID.sub("", error)
        counts[reason] = counts.get(reason, 0) + 1
    parts = [
        f"{error} ({n} row{'s' if n != 1 else ''})"
        for error, n in sorted(counts.items(), key=lambda kv: -kv[1])
    ]
    head = (
        f"All {total} request(s) failed at stage '{stage}'"
        if len(errors) >= total
        else f"{len(errors)} of {total} request(s) failed at stage '{stage}'"
    )
    return f"{head}: {join_reasons(parts)}"


def _poll_outcome(
    session: Session,
    provider: BatchProvider,
    batch_job: BatchJob,
    assessment_id: UUID,
) -> tuple[str, list[dict[str, Any]] | None]:
    """Poll a stage batch. Returns ('processing'|'completed'|'failed', results)."""
    status_result = poll_batch_status(
        session=session, provider=provider, batch_job=batch_job
    )
    session.refresh(batch_job)
    status = batch_job.provider_status

    if status in _SUCCESS_STATUSES:
        counts = status_result.get("request_counts") or {}
        if counts.get("completed", 0) == 0 and (
            counts.get("failed", 0) > 0
            or status_result.get("error_file_id")
            or status_result.get("error_message")
        ):
            # Nothing succeeded, but each row's reason is still in the provider results.
            _record_job_reason(session, batch_job, status_result)
            return "failed", _fetch_failed_rows(provider, batch_job)
        if batch_job.provider_output_file_id:
            results, _ = process_completed_batch(
                session=session,
                provider=provider,
                batch_job=batch_job,
                subdirectory=stage_batch_prefix(assessment_id, batch_job.id),
            )
            # Rows OpenAI rejected live only in the error file; without them they would
            # read as "no output, no error" and the stage could finish COMPLETED.
            if batch_job.provider_error_file_id:
                try:
                    results = [
                        *results,
                        *error_file_entries(provider, batch_job.provider_error_file_id),
                    ]
                except Exception:
                    logger.warning(
                        "[_poll_outcome] Provider error file unreadable | batch_job_id=%s",
                        batch_job.id,
                        exc_info=True,
                    )
            return "completed", results
        return "processing", None  # output not ready yet
    if status in _FAILED_STATUSES:
        _record_job_reason(session, batch_job, status_result)
        return "failed", _fetch_failed_rows(provider, batch_job)
    return "processing", None


def _record_job_reason(
    session: Session, batch_job: BatchJob, status_result: dict[str, Any]
) -> None:
    """Store the provider's own reason for a failed batch on this assessment's batch job."""
    reason = job_failure_reason(batch_job.provider, status_result)
    if reason and reason != batch_job.error_message:
        update_batch_job(
            session=session,
            batch_job=batch_job,
            batch_job_update=BatchJobUpdate(error_message=reason),
        )


def _finalize(
    session: Session,
    execution: AssessmentRun,
    assessment: Assessment,
    bag: BatchRunState,
) -> None:
    from app.services.assessment.api.callbacks import deliver
    from app.services.assessment.api.result_files import finalize_result_files
    from app.services.assessment.api.results import build_result

    bag["stage"] = bag["pipeline"][-1]["stage"]
    bag["stage_status"] = StageStatus.COMPLETED.value
    api.save_execution_state(session=session, execution=execution, state=bag)

    result = build_result(session=session, assessment=assessment)
    errors = sum(1 for item in result.items if item.error)
    if result.items and errors == len(result.items):
        status = AssessmentStatus.FAILED
    elif errors:
        status = AssessmentStatus.COMPLETED_WITH_ERRORS
    else:
        status = AssessmentStatus.COMPLETED

    # A partly failed run keeps a null run-level error; its rows carry their own.
    failure_message = None
    if status == AssessmentStatus.FAILED:
        row_errors = {
            str(i): item.error for i, item in enumerate(result.items) if item.error
        }
        failure_message = summarize_row_errors(
            bag["stage"], row_errors, len(result.items)
        )
        execution.error_message = failure_message
    api.update_status(session=session, obj=execution, status=status)
    api.update_status(session=session, obj=assessment, status=status)
    logger.info(
        "[_finalize] Completed | execution_id=%s | status=%s | items=%s | errors=%s",
        execution.id,
        status,
        len(result.items),
        errors,
    )

    # Before the callback check: durability must not depend on a callback existing.
    finalize_result_files(
        session=session,
        execution=execution,
        assessment=assessment,
        bag=bag,
        failure_message=failure_message,
    )

    callback_url = bag.get("callback_url")
    if callback_url:
        deliver(
            session=session,
            assessment=assessment,
            result=result,
            callback_url=callback_url,
            request_metadata=bag.get("request_metadata"),
            failure_message=failure_message,
        )


def _submit_failed(
    session: Session,
    execution: AssessmentRun,
    assessment: Assessment,
    bag: BatchRunState,
    blob: AssessmentConfigBlob,
    stage: str,
    exc: Exception,
) -> dict[str, bool]:
    """Fail the run with the provider's own reason for rejecting the submission."""
    if isinstance(exc, (BatchSubmissionRejectedError, ValueError)):
        message = str(exc)  # already written for the client
    else:
        # The config may be what failed, so resolving its provider must not raise here.
        try:
            provider_name = stage_provider_model(blob, stage)[0]
        except Exception:
            provider_name = bag.get("provider") or "provider"
        message = describe_exception(provider_name, exc)
        logger.error(
            "[_submit_failed] Submission failed | execution_id=%s | stage=%s",
            execution.id,
            stage,
            exc_info=exc,
        )
    _fail(session, execution, assessment, bag, message)
    return {"requeue": False}


def _fail(
    session: Session,
    execution: AssessmentRun,
    assessment: Assessment,
    bag: BatchRunState,
    message: str,
) -> None:
    from app.services.assessment.api.callbacks import deliver
    from app.services.assessment.api.result_files import finalize_result_files
    from app.services.assessment.api.results import build_result

    if not (message or "").strip():
        # Never hand the client a failure with no reason; flag the code path that did.
        logger.error("[_fail] Empty failure message | execution_id=%s", execution.id)
        message = f"Stage '{bag.get('stage')}' failed and no reason was recorded"
    bag["stage_status"] = StageStatus.FAILED.value
    bag["error"] = message
    api.save_execution_state(session=session, execution=execution, state=bag)
    execution.error_message = message
    api.update_status(session=session, obj=execution, status=AssessmentStatus.FAILED)
    api.update_status(session=session, obj=assessment, status=AssessmentStatus.FAILED)
    logger.error(
        "[_fail] Execution failed | execution_id=%s | message=%s", execution.id, message
    )

    # Before the callback check: durability must not depend on a callback existing.
    finalize_result_files(
        session=session,
        execution=execution,
        assessment=assessment,
        bag=bag,
        failure_message=message,
    )

    callback_url = bag.get("callback_url")
    if callback_url:
        result = build_result(session=session, assessment=assessment)
        deliver(
            session=session,
            assessment=assessment,
            result=result,
            callback_url=callback_url,
            request_metadata=bag.get("request_metadata"),
            failure_message=message,
        )


def _advance_or_finalize(
    *,
    session: Session,
    execution: AssessmentRun,
    assessment: Assessment,
    blob: AssessmentConfigBlob,
    bag: BatchRunState,
    stage: str,
    organization_id: int,
    project_id: int,
) -> dict[str, bool]:
    """Move past a just-completed stage: submit the next one, or finalize if last.

    A stage whose row subset is empty (all rows gated out upstream) submits no batch
    (``_submit_stage`` returns False); it is treated as completed and skipped, recursing
    so a chain of empty stages still terminates at ``_finalize``.
    """
    from app.services.assessment.api.submission_store import SubmissionUnavailableError

    nxt = next_stage(bag["pipeline"], stage)
    if nxt is None:
        _finalize(session, execution, assessment, bag)
        return {"requeue": False}
    try:
        bag["stage"] = nxt
        bag["stage_status"] = StageStatus.PENDING.value
        submitted = _submit_stage(
            session=session,
            execution=execution,
            assessment=assessment,
            blob=blob,
            bag=bag,
            stage=nxt,
            organization_id=organization_id,
            project_id=project_id,
        )
    except SubmissionUnavailableError as exc:
        # Storage blip, not a bad run: the stage is still PENDING, so retry the task.
        logger.warning(
            "[_advance_or_finalize] Submission unreadable, will retry | "
            "execution_id=%s | stage=%s | %s",
            execution.id,
            nxt,
            exc,
        )
        return {"requeue": True}
    except Exception as exc:
        return _submit_failed(
            session,
            execution,
            assessment,
            bag,
            blob,
            nxt,
            exc,
        )
    if not submitted:
        bag["stage_status"] = StageStatus.COMPLETED.value
        api.save_execution_state(session=session, execution=execution, state=bag)
        return _advance_or_finalize(
            session=session,
            execution=execution,
            assessment=assessment,
            blob=blob,
            bag=bag,
            stage=nxt,
            organization_id=organization_id,
            project_id=project_id,
        )
    return {"requeue": True}


def run_batch_stage(
    *, execution_id: int, organization_id: int, project_id: int
) -> dict[str, bool]:
    """Run one step of the staged pipeline. Returns ``{"requeue": bool}``.

    Idempotent: keyed off ``stage_status`` in the bag — a redelivery either re-polls
    the in-flight batch or re-submits a stage that was never dispatched.
    """
    # Lazy (like callbacks/results below): result_files imports PipelineStage from this module.
    from app.services.assessment.api.result_files import record_stage_dump
    from app.services.assessment.api.submission_store import SubmissionUnavailableError

    with Session(engine) as session:
        execution = session.exec(
            select(AssessmentRun)
            .where(col(AssessmentRun.id) == execution_id)
            .with_for_update(skip_locked=True)
        ).first()
        if execution is None:
            logger.warning(
                "[run_batch_stage] execution_id=%s missing or held by another task",
                execution_id,
            )
            return {"requeue": False}
        assessment = session.get(Assessment, execution.assessment_id)
        if assessment is None:
            logger.error(
                "[run_batch_stage] parent assessment missing | execution_id=%s",
                execution_id,
            )
            return {"requeue": False}
        if execution.status in (
            AssessmentStatus.COMPLETED,
            AssessmentStatus.COMPLETED_WITH_ERRORS,
            AssessmentStatus.FAILED,
        ):
            return {"requeue": False}

        bag = cast(BatchRunState, dict(execution.execution or {}))
        stage = bag.get("stage")
        stage_status = bag.get("stage_status")
        if not stage or not bag.get("pipeline"):
            logger.error(
                "[run_batch_stage] uninitialised bag | execution_id=%s", execution_id
            )
            return {"requeue": False}

        # Entry log: distinguishes "the task never ran" from "it ran and did nothing".
        logger.info(
            "[run_batch_stage] Step | execution_id=%s | stage=%s | stage_status=%s",
            execution_id,
            stage,
            stage_status,
        )

        # Resolving the stored blob can raise (deleted config version -> 404, or an
        # invalid/old-shape blob). Route these to _fail so the client gets a terminal
        # callback instead of the run stranding in PROCESSING.
        try:
            blob = api.get_config_blob(
                session=session, execution=execution, project_id=project_id
            )
        except Exception as exc:
            _fail(session, execution, assessment, bag, str(exc))
            return {"requeue": False}

        if stage_status == StageStatus.PENDING:
            try:
                submitted = _submit_stage(
                    session=session,
                    execution=execution,
                    assessment=assessment,
                    blob=blob,
                    bag=bag,
                    stage=stage,
                    organization_id=organization_id,
                    project_id=project_id,
                )
            except SubmissionUnavailableError as exc:
                # Storage blip, not a bad run: the stage stays PENDING, retry the task.
                logger.warning(
                    "[run_batch_stage] Submission unreadable, will retry | "
                    "execution_id=%s | stage=%s | %s",
                    execution_id,
                    stage,
                    exc,
                )
                return {"requeue": True}
            except Exception as exc:
                return _submit_failed(
                    session,
                    execution,
                    assessment,
                    bag,
                    blob,
                    stage,
                    exc,
                )
            if not submitted:
                # Empty subset (all rows gated out): the stage is done — advance/finalize
                # rather than re-submitting a PENDING stage forever.
                bag["stage_status"] = StageStatus.COMPLETED.value
                api.save_execution_state(
                    session=session, execution=execution, state=bag
                )
                return _advance_or_finalize(
                    session=session,
                    execution=execution,
                    assessment=assessment,
                    blob=blob,
                    bag=bag,
                    stage=stage,
                    organization_id=organization_id,
                    project_id=project_id,
                )
            return {"requeue": True}

        # stage_status == PROCESSING: poll the in-flight batch.
        batch_id = (bag.get("stage_batches") or {}).get(stage)
        batch_job = (
            get_batch_job(session=session, batch_job_id=batch_id) if batch_id else None
        )
        if batch_job is None:
            _fail(session, execution, assessment, bag, f"Stage {stage} batch not found")
            return {"requeue": False}

        try:
            provider = _build_batch_provider(
                session=session,
                provider_name=bag["provider"],
                organization_id=organization_id,
                project_id=project_id,
            )
            outcome, results = _poll_outcome(
                session, provider, batch_job, assessment.id
            )
        except Exception as exc:
            # Transient (network/provider hiccup) — the batch is still running; retry.
            logger.warning(
                "[run_batch_stage] poll error, will retry | execution_id=%s | stage=%s | %s",
                execution_id,
                stage,
                exc,
            )
            return {"requeue": True}

        if outcome == "processing":
            return {"requeue": True}
        if outcome == "failed":
            message = batch_job.error_message or f"Stage {stage} batch failed"
            if results:
                parsed = parse_batch_results(results, bag["provider"])
                stage_errors = {
                    str(idx): out["error"]
                    for idx, out in parsed.items()
                    if out.get("error")
                }
                if stage_errors:
                    kind = _stage_kind(bag["pipeline"], stage)
                    subset = _row_subset(bag, stage, kind, execution.total_items)
                    for idx in subset:
                        if idx not in parsed:
                            stage_errors[str(idx)] = MISSING_RESULT_ERROR
                    bag.setdefault("stage_errors", {})[stage] = stage_errors
                    message = summarize_row_errors(stage, stage_errors, len(subset))
                    update_batch_job(
                        session=session,
                        batch_job=batch_job,
                        batch_job_update=BatchJobUpdate(error_message=message),
                    )
            _fail(session, execution, assessment, bag, message)
            return {"requeue": False}

        # outcome == "completed"
        kind = _stage_kind(bag["pipeline"], stage)
        parsed = parse_batch_results(results or [], bag["provider"])
        _record_stage(bag, stage, kind, parsed)
        bag["stage_status"] = StageStatus.COMPLETED.value

        stage_errors: dict[str, str] = {}
        for idx, out in parsed.items():
            error = out.get("error")
            if error:
                stage_errors[str(idx)] = error
        # A row absent from both the output and the error file would otherwise look clean.
        for idx in _row_subset(bag, stage, kind, execution.total_items):
            if idx not in parsed:
                stage_errors[str(idx)] = MISSING_RESULT_ERROR
        bag.setdefault("stage_errors", {})[stage] = stage_errors

        bag.setdefault("stage_output_urls", {})[stage] = batch_job.raw_output_url
        # Per stage, not only at terminal time: a run that never terminates still has dumps.
        record_stage_dump(
            session=session,
            assessment=assessment,
            stage=stage,
            url=batch_job.raw_output_url,
        )
        api.save_execution_state(session=session, execution=execution, state=bag)

        return _advance_or_finalize(
            session=session,
            execution=execution,
            assessment=assessment,
            blob=blob,
            bag=bag,
            stage=stage,
            organization_id=organization_id,
            project_id=project_id,
        )
