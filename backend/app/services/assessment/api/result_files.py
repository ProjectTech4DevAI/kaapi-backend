"""Durable result dumps for the BATCH API-client path.

Records every provider dump on ``assessment.result_files`` as ``{stage: {object_store_url}}``,
builds ``errors.jsonl`` only when there is something to report, and presigns both into the
callback envelope. Nothing here raises: a missing dump degrades to a missing key.
"""

import logging
from collections.abc import Mapping
from enum import StrEnum
from typing import Any
from uuid import UUID

from sqlmodel import Session

from app.core.cloud import get_cloud_storage
from app.core.config import settings
from app.core.storage_utils import upload_jsonl_to_object_store
from app.crud.assessment import api
from app.crud.job import get_batch_job
from app.models.assessment import (
    Assessment,
    AssessmentResultFiles,
    AssessmentRun,
    BatchRunState,
)
from app.models.batch_job import BatchJob
from app.services.assessment.api.batch import (
    _build_batch_provider,
    error_file_entries,
)
from app.services.assessment.validators import (
    ERRORS_FILENAME,
    assessment_prefix,
)

logger = logging.getLogger(__name__)

ERRORS_FILE_KIND = "errors"

# 86400 is the storage layer's own ceiling, so the presigned urls live exactly one day.
SIGNED_URL_EXPIRY_SECONDS = settings.MAX_SIGNED_URL_EXPIRY_SECONDS


class ErrorRecordEnum(StrEnum):
    """``type`` tag on each errors.jsonl row, so the file is self-describing."""

    EXECUTION_ERROR = "execution_error"
    ROW_ERROR = "row_error"
    PROVIDER_ERROR_FILE = "provider_error_file"
    PROVIDER_ERROR_FILE_UNAVAILABLE = "provider_error_file_unavailable"


def record_stage_dump(
    *,
    session: Session,
    assessment: Assessment,
    stage: str,
    url: str | None,
) -> None:
    """Record one stage's dump on the parent row as soon as the stage completes.

    No-op on a falsy url: ``process_completed_batch`` swallows a failed upload.
    """
    if not url:
        logger.warning(
            "[record_stage_dump] No dump url to record | assessment_id=%s | stage=%s",
            assessment.id,
            stage,
        )
        return

    api.set_result_files(
        session=session,
        assessment=assessment,
        files={stage: {"object_store_url": url}},
    )


def _row_error_rows(stage_errors: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    """Per-row errors captured at parse time, flattened across stages."""
    rows: list[dict[str, Any]] = []
    for stage, errors in stage_errors.items():
        for row_index, error in errors.items():
            rows.append(
                {
                    "type": ErrorRecordEnum.ROW_ERROR.value,
                    "stage": stage,
                    "row_index": int(row_index) if row_index.isdigit() else row_index,
                    "error": error,
                }
            )
    return rows


def _error_file_rows(
    *, session: Session, assessment: Assessment, stage: str, batch_job: BatchJob
) -> list[dict[str, Any]]:
    """Parsed lines of one stage batch's provider error file (OpenAI only).

    Degrades to a single ``provider_error_file_unavailable`` row: the client still learns
    the file existed and could not be read.
    """
    file_id = batch_job.provider_error_file_id
    if not file_id:
        return []

    try:
        provider = _build_batch_provider(
            session=session,
            provider_name=batch_job.provider,
            organization_id=assessment.organization_id,
            project_id=assessment.project_id,
        )
        entries = error_file_entries(provider, file_id)
    except Exception as exc:
        # Provider SDKs raise heterogeneous types here and the dump is best-effort.
        message = (
            f"[KAAPI] Could not download the provider error file "
            f"(code: {type(exc).__name__}): {exc}"
        )
        logger.error(
            "[_error_file_rows] %s | batch_job_id=%s | stage=%s",
            message,
            batch_job.id,
            stage,
            exc_info=True,
        )
        return [
            {
                "type": ErrorRecordEnum.PROVIDER_ERROR_FILE_UNAVAILABLE.value,
                "stage": stage,
                "provider_error_file_id": file_id,
                "error": message,
            }
        ]

    return [
        {
            "type": ErrorRecordEnum.PROVIDER_ERROR_FILE.value,
            "stage": stage,
            "provider_error_file_id": file_id,
            "entry": entry,
        }
        for entry in entries
    ]


def build_and_upload_errors(
    *,
    session: Session,
    execution: AssessmentRun,
    assessment: Assessment,
    bag: BatchRunState,
    failure_message: str | None,
) -> str | None:
    """Assemble and upload the run's ``errors.jsonl``; ``None`` when there is nothing
    to report, so a clean run leaves no empty object behind."""
    rows: list[dict[str, Any]] = []
    if failure_message:
        rows.append(
            {
                "type": ErrorRecordEnum.EXECUTION_ERROR.value,
                "stage": bag.get("stage"),
                "error": failure_message,
            }
        )
    rows.extend(_row_error_rows(bag.get("stage_errors") or {}))
    for stage, batch_job_id in (bag.get("stage_batches") or {}).items():
        batch_job = (
            get_batch_job(session=session, batch_job_id=batch_job_id)
            if batch_job_id
            else None
        )
        if batch_job is not None:
            rows.extend(
                _error_file_rows(
                    session=session,
                    assessment=assessment,
                    stage=stage,
                    batch_job=batch_job,
                )
            )

    if not rows:
        return None

    try:
        storage = get_cloud_storage(session=session, project_id=assessment.project_id)
    except Exception:
        logger.error(
            "[build_and_upload_errors] Storage unavailable, no errors dump | "
            "execution_id=%s | rows=%s",
            execution.id,
            len(rows),
            exc_info=True,
        )
        return None

    url = upload_jsonl_to_object_store(
        storage=storage,
        results=rows,
        filename=ERRORS_FILENAME,
        subdirectory=assessment_prefix(assessment.id),
    )
    logger.info(
        "[build_and_upload_errors] Errors dump %s | execution_id=%s | rows=%s | url=%s",
        "uploaded" if url else "upload failed",
        execution.id,
        len(rows),
        url,
    )
    return url


def finalize_result_files(
    *,
    session: Session,
    execution: AssessmentRun,
    assessment: Assessment,
    bag: BatchRunState,
    failure_message: str | None = None,
) -> None:
    """Persist every stage dump plus the run's errors.jsonl at terminal time.

    Idempotent (a re-merge replaces only its own kind), so a redelivered tick is
    harmless. Never raises: durability is best-effort, terminating the run is not.
    """
    try:
        files: dict[str, dict[str, Any]] = {}
        for stage, url in (bag.get("stage_output_urls") or {}).items():
            if not url:
                continue
            files[stage] = {"object_store_url": url}

        errors_url = build_and_upload_errors(
            session=session,
            execution=execution,
            assessment=assessment,
            bag=bag,
            failure_message=failure_message,
        )
        if errors_url:
            files[ERRORS_FILE_KIND] = {"object_store_url": errors_url}

        if files:
            api.set_result_files(session=session, assessment=assessment, files=files)
    except Exception:
        logger.error(
            "[finalize_result_files] Could not persist result files | "
            "assessment_id=%s | execution_id=%s",
            assessment.id,
            execution.id,
            exc_info=True,
        )


def presign_urls(
    *, session: Session, project_id: int, assessment_id: UUID, urls: dict[str, str]
) -> dict[str, str]:
    """Presign each ``{kind: object_store_url}`` for one day.

    A presign failure drops only that kind; storage being unavailable drops them all.
    """
    signed: dict[str, str] = {}
    if not urls:
        return signed

    try:
        storage = get_cloud_storage(session=session, project_id=project_id)
    except Exception:
        logger.error(
            "[presign_urls] Storage unavailable, returning no urls | assessment_id=%s",
            assessment_id,
            exc_info=True,
        )
        return signed

    for kind, object_store_url in urls.items():
        try:
            signed[kind] = storage.get_signed_url(
                object_store_url, expires_in=SIGNED_URL_EXPIRY_SECONDS
            )
        except Exception:
            logger.error(
                "[presign_urls] Presign failed, dropping kind | "
                "assessment_id=%s | kind=%s",
                assessment_id,
                kind,
                exc_info=True,
            )

    return signed


def recorded_file_urls(
    result_files: Mapping[str, Mapping[str, str] | None],
) -> dict[str, str]:
    """``{kind: object_store_url}`` of every file recorded on ``assessment.result_files``."""
    urls: dict[str, str] = {}
    for kind, record in result_files.items():
        object_store_url = (record or {}).get("object_store_url")
        if object_store_url:
            urls[kind] = object_store_url
    return urls


def presign_result_files(
    *, session: Session, assessment: Assessment
) -> AssessmentResultFiles:
    """Presign every recorded result file for the callback envelope's ``metadata``.

    An unset field means no such dump; a presign failure leaves just that field null.
    """
    signed = presign_urls(
        session=session,
        project_id=assessment.project_id,
        assessment_id=assessment.id,
        urls=recorded_file_urls(assessment.result_files),
    )
    return AssessmentResultFiles.model_validate(signed)
