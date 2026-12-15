"""Assemble the BATCH API-client result for the webhook, and the list/poll payloads.

The list and poll payloads carry metadata and signed file URLs only. For the webhook,
one result unit per input row. Gate-failed rows carry ``assessment=null`` plus
their pre-filter verdicts; gate-passed rows carry the assessment call's parsed
output. Pre-filter verdicts live in the execution bag; assessment outputs are
streamed back from object storage.
"""

import logging
from typing import Any, cast

from sqlmodel import Session

from app.core.cloud import get_cloud_storage
from app.core.cloud.storage import ObjectNotFoundError
from app.crud.assessment import api
from app.models.assessment import (
    Assessment,
    AssessmentBatchResult,
    AssessmentConfigRef,
    AssessmentCounts,
    AssessmentDetailFiles,
    AssessmentDetailResponse,
    AssessmentOutput,
    AssessmentResult,
    AssessmentRun,
    AssessmentStatus,
    AssessmentSubmission,
    AssessmentSummary,
    BatchRunState,
    StageStatus,
    ParsedResult,
    PreFilter,
    PreFilterVerdict,
    Verdict,
)
from app.services.assessment.api.batch import PipelineStage, parse_batch_results
from app.services.assessment.api.result_files import presign_urls, recorded_file_urls
from app.services.assessment.validators import submission_rows_url
from app.services.assessment.utils.parsing import (
    parse_assessment_text,
    parse_stored_results,
)

logger = logging.getLogger(__name__)

INPUT_FILE_KIND = "input"


def _verdict_obj(verdict: Verdict | None) -> PreFilterVerdict | None:
    if not verdict:
        return None
    return PreFilterVerdict(
        verdict=bool(verdict.get("verdict")),
        reasoning=str(verdict.get("reasoning") or ""),
    )


def _load_assessment_outputs(
    session: Session, bag: BatchRunState, project_id: int
) -> tuple[dict[int, ParsedResult], str | None]:
    """Stream + parse the assessment stage output. Returns ``(outputs, load_error)``.

    ``load_error`` is set only on a failed read of a present URL, so the caller
    can flag it per-row instead of mistaking it for a clean run. Missing URL
    (all rows gated) is a legit empty, not an error.
    """
    url = (bag.get("stage_output_urls") or {}).get(PipelineStage.ASSESSMENT.value)
    if not url:
        return {}, None
    try:
        storage = get_cloud_storage(session=session, project_id=project_id)
        raw = parse_stored_results(storage.stream(url).read().decode("utf-8"))
        return parse_batch_results(raw, bag.get("provider")), None
    except Exception as exc:
        logger.warning(
            "[_load_assessment_outputs] Could not read assessment output | url=%s | %s",
            url,
            exc,
        )
        return {}, "Assessment output could not be read from storage."


def build_result(
    *,
    session: Session,
    assessment: Assessment,
    execution: AssessmentRun | None = None,
) -> AssessmentBatchResult:
    """Build the per-row result from stored verdicts (bag) + assessment output (store).

    Status lives on the response envelope (sourced from the parent assessment), so this
    result body carries only the rows and their tallies. Pass ``execution`` when the
    caller already holds it, so a poll does not re-query it.
    """
    if execution is None:
        executions = api.list_executions(session=session, assessment_id=assessment.id)
        execution = executions[0] if executions else None
    bag = cast(BatchRunState, (execution.execution or {}) if execution else {})

    # Off the execution, not re-derived: the terminal path must not fetch rows to count them.
    total_items = execution.total_items if execution else 0

    gate_passed = bag.get("gate_passed") or [True] * total_items
    verdicts = bag.get("verdicts") or {}
    outputs, load_error = _load_assessment_outputs(session, bag, assessment.project_id)
    # Rows the provider rejected are absent from the output dump; the bag kept their error.
    # Errors of the last stage: the assessment, or the pre-filter when there is none.
    last_stage = (bag.get("pipeline") or [{}])[-1].get("stage")
    error_stage = (
        bag.get("stage")
        if bag.get("stage_status") == StageStatus.FAILED.value
        else last_stage
    )
    row_errors = (bag.get("stage_errors") or {}).get(error_stage, {})

    tr_verdicts = verdicts.get(PipelineStage.TOPIC_RELEVANCE.value, {})

    items: list[AssessmentResult] = []
    counts = AssessmentCounts()
    for idx in range(total_items):
        # dict shape is the config's own json_output_schema (runtime-defined, no fixed
        # model); str for free-text output, None when gated/failed.
        assessment_output: dict[str, Any] | str | None = None
        error: str | None = None
        if gate_passed[idx]:
            if idx in outputs:
                out = outputs[idx]
                assessment_output = parse_assessment_text(out)
                error = out.get("error")
            elif str(idx) in row_errors:
                error = row_errors[str(idx)]
            elif load_error:
                error = load_error
            # The batch never produced this row (rejected at submit, batch-level failure).
            if (
                error is None
                and assessment_output is None
                and execution is not None
                and execution.status == AssessmentStatus.FAILED
            ):
                error = execution.error_message

        topic_relevance = _verdict_obj(tr_verdicts.get(str(idx)))
        pre_filter = (
            PreFilter(topic_relevance=topic_relevance) if topic_relevance else None
        )
        items.append(
            AssessmentResult(
                output=AssessmentOutput(
                    assessment=assessment_output,
                    pre_filter=pre_filter,
                ),
                error=error,
            )
        )

        if assessment_output is not None:
            counts.assessed += 1
        if not gate_passed[idx]:
            counts.filtered += 1
        if error:
            counts.errors += 1

    return AssessmentBatchResult(
        total_items=total_items,
        counts=counts,
        items=items,
    )


def build_summary(row: api.AssessmentListRow) -> AssessmentSummary:
    """List row for one assessment, from metadata columns; never touches storage."""
    assessment, execution, submission_name, progress = row
    progress = progress or {"stage": None, "stage_status": None, "stages": None}
    config = (
        AssessmentConfigRef(id=execution.config_id, version=execution.config_version)
        if execution
        else None
    )
    return AssessmentSummary(
        assessment_id=assessment.id,
        method=assessment.method,
        status=assessment.status,
        experiment_name=assessment.experiment_name,
        submission_id=assessment.submission_id,
        submission_name=submission_name,
        config=config,
        total_items=execution.total_items if execution else 0,
        stages=progress["stages"] or [],
        stage=progress["stage"],
        stage_status=progress["stage_status"],
        error=execution.error_message if execution else None,
        inserted_at=assessment.inserted_at,
        updated_at=assessment.updated_at,
    )


def _submission_input_url(session: Session, assessment: Assessment) -> str | None:
    """Object-store url of the rows the run was submitted with.

    Uploads that predate the parsed ``submission.jsonl`` only have the original file.
    """
    if assessment.submission_input:
        return assessment.submission_input
    if not assessment.submission_id:
        return None
    submission = session.get(AssessmentSubmission, assessment.submission_id)
    if not submission:
        return None
    rows_url = submission_rows_url(submission.object_store_url)
    try:
        get_cloud_storage(session=session, project_id=assessment.project_id).head(
            rows_url
        )
    except ObjectNotFoundError:
        return submission.object_store_url
    except Exception:
        logger.warning(
            "[_submission_input_url] Could not check parsed rows, signing them anyway | "
            "assessment_id=%s",
            assessment.id,
            exc_info=True,
        )
    return rows_url


def build_detail(
    *, session: Session, assessment: Assessment
) -> AssessmentDetailResponse:
    """Poll payload: the summary plus signed URLs of the run's files; no rows inline.

    Stage dumps come from ``result_files``, else from the bag for runs that predate it.
    """
    rows = api.list_assessments_with_execution(
        session=session,
        organization_id=assessment.organization_id,
        project_id=assessment.project_id,
        assessment_id=assessment.id,
        limit=1,
    )

    urls = recorded_file_urls(assessment.result_files)
    stage_urls = api.get_stage_output_urls(session=session, assessment_id=assessment.id)
    for stage, url in stage_urls.items():
        if url:
            urls.setdefault(stage, url)

    input_url = _submission_input_url(session, assessment)
    if input_url:
        urls[INPUT_FILE_KIND] = input_url

    signed = presign_urls(
        session=session,
        project_id=assessment.project_id,
        assessment_id=assessment.id,
        urls=urls,
    )
    return AssessmentDetailResponse(
        **build_summary(rows[0]).model_dump(),
        files=AssessmentDetailFiles.model_validate(signed),
    )
