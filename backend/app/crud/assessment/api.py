"""Assessment API-client CRUD — method-based Assessment / AssessmentRun writes.

Kept separate from the UI-only crud (core/cron/processing/batch):
writes only the new method-based columns and leaves the RUN-only `execution`
and `submission_id` fields NULL.
"""

import logging
from typing import Any, TypeVar, cast
from uuid import UUID, uuid4

from fastapi import HTTPException
from pydantic import JsonValue
from sqlalchemy import ColumnElement, func, literal_column, update
from sqlalchemy import cast as sa_cast
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import QueryableAttribute, defer, load_only
from sqlalchemy.orm.attributes import flag_modified
from sqlmodel import Session, col, select

from app.core import cache
from app.core.config import settings
from app.core.util import now
from app.crud.config.config import ConfigCrud, config_blob_cache_key
from app.crud.config.version import ConfigVersionCrud
from app.models.assessment import (
    Assessment,
    AssessmentMethod,
    AssessmentRun,
    AssessmentStatus,
    AssessmentSubmission,
    BatchRunState,
    StageProgress,
)
from app.models.config.assessment_blob import AssessmentConfigBlob
from app.models.config.config import Config, ConfigTag
from app.models.config.version import ConfigVersion

logger = logging.getLogger(__name__)

# update_status works on either status-bearing row; the TypeVar preserves which.
StatusModel = TypeVar("StatusModel", Assessment, AssessmentRun)

AssessmentListRow = tuple[
    Assessment, AssessmentRun | None, str | None, StageProgress | None
]

PIPELINE_STAGES_PATH = "$.pipeline[*].stage"

LIST_ASSESSMENT_COLUMNS = cast(
    tuple[QueryableAttribute[object], ...],
    (
        Assessment.method,
        Assessment.status,
        Assessment.experiment_name,
        Assessment.submission_id,
        Assessment.inserted_at,
        Assessment.updated_at,
    ),
)
LIST_EXECUTION_COLUMNS = cast(
    tuple[QueryableAttribute[object], ...],
    (
        AssessmentRun.config_id,
        AssessmentRun.config_version,
        AssessmentRun.total_items,
        AssessmentRun.error_message,
    ),
)


def create_assessment(
    *,
    session: Session,
    method: AssessmentMethod,
    input: dict[str, Any] | None,
    organization_id: int,
    project_id: int,
    assessment_id: UUID | None = None,
    submission_id: UUID | None = None,
    submission_input: str | None = None,
    experiment_name: str | None = None,
) -> Assessment:
    """Insert the parent row; pass ``assessment_id`` when the object key already used it."""
    assessment = Assessment(
        id=assessment_id or uuid4(),
        method=method,
        input=input,
        submission_id=submission_id,
        submission_input=submission_input,
        experiment_name=experiment_name,
        status=AssessmentStatus.PENDING,
        organization_id=organization_id,
        project_id=project_id,
    )
    session.add(assessment)
    session.commit()
    session.refresh(assessment)
    logger.info(
        f"[create_assessment] Created | assessment_id: {assessment.id} | "
        f"method: {method} | org: {organization_id} | project: {project_id}"
    )
    return assessment


def set_assessment_job(
    *, session: Session, assessment: Assessment, job_id: UUID
) -> Assessment:
    assessment.job_id = job_id
    assessment.updated_at = now()
    session.add(assessment)
    session.commit()
    session.refresh(assessment)
    logger.info(
        f"[set_assessment_job] Linked job | assessment_id: {assessment.id} | job_id: {job_id}"
    )
    return assessment


def create_execution(
    *,
    session: Session,
    assessment_id: UUID,
    config_id: UUID,
    config_version: int,
    total_items: int,
) -> AssessmentRun:
    execution = AssessmentRun(
        assessment_id=assessment_id,
        config_id=config_id,
        config_version=config_version,
        status=AssessmentStatus.PENDING,
        total_items=total_items,
    )
    session.add(execution)
    session.commit()
    session.refresh(execution)
    logger.info(
        f"[create_execution] Created | execution_id: {execution.id} | "
        f"assessment_id: {assessment_id} | config_id: {config_id} v{config_version}"
    )
    return execution


def set_execution_batch_job(
    *, session: Session, execution: AssessmentRun, batch_job_id: int
) -> AssessmentRun:
    execution.batch_job_id = batch_job_id
    execution.updated_at = now()
    session.add(execution)
    session.commit()
    session.refresh(execution)
    logger.info(
        f"[set_execution_batch_job] Linked batch job | execution_id: {execution.id} | "
        f"batch_job_id: {batch_job_id}"
    )
    return execution


def save_execution_state(
    *, session: Session, execution: AssessmentRun, state: BatchRunState
) -> AssessmentRun:
    """Persist the whole staged-batch runtime bag onto ``execution.execution``.

    JSONB in-place mutation is invisible to SQLAlchemy, so we reassign the column
    and flag it modified rather than mutating the existing dict.
    """
    # mypy treats a TypedDict as incompatible with the column's plain dict[str, Any];
    # the cast is erased at runtime (a TypedDict already is a dict).
    execution.execution = cast(dict[str, Any], state)
    flag_modified(execution, "execution")
    execution.updated_at = now()
    session.add(execution)
    session.commit()
    session.refresh(execution)
    logger.info(
        f"[save_execution_state] Saved | execution_id: {execution.id} | "
        f"stage: {state.get('stage')} | stage_status: {state.get('stage_status')}"
    )
    return execution


def set_result_files(
    *, session: Session, assessment: Assessment, files: dict[str, dict[str, Any]]
) -> Assessment:
    """Shallow-merge ``files`` into ``assessment.result_files``, one record per file kind.

    The merge is server-side (``||``, right-hand side wins per key) because two drivers
    can touch this row within the same second; a read-modify-write would drop the loser's
    kinds instead of keeping both.
    """
    statement = (
        update(Assessment)
        .where(col(Assessment.id) == assessment.id)
        .values(
            result_files=col(Assessment.result_files).op("||")(sa_cast(files, JSONB)),
            updated_at=now(),
        )
    )
    try:
        session.exec(statement)
        session.commit()
    except Exception:
        session.rollback()
        raise
    session.refresh(assessment)
    logger.info(
        f"[set_result_files] Merged result files | assessment_id: {assessment.id} | "
        f"kinds: {sorted(files)}"
    )
    return assessment


def update_status(
    *, session: Session, obj: StatusModel, status: AssessmentStatus
) -> StatusModel:
    """Set status on an Assessment or AssessmentRun; both carry `status`/`updated_at`."""
    obj.status = status
    obj.updated_at = now()
    session.add(obj)
    session.commit()
    session.refresh(obj)
    logger.info(
        f"[update_status] Updated | {type(obj).__name__}: {obj.id} | status: {status}"
    )
    return obj


def _move_execution(
    *,
    session: Session,
    execution_id: int,
    from_statuses: tuple[AssessmentStatus, ...],
    values: dict[str, AssessmentStatus | BatchRunState | str | None],
) -> bool:
    """One conditional UPDATE, so of two deliveries of a task only one moves the run; the caller commits."""
    moved = session.exec(
        update(AssessmentRun)
        .where(
            col(AssessmentRun.id) == execution_id,
            col(AssessmentRun.status).in_(from_statuses),
        )
        .values(**values, updated_at=now())
    )
    return moved.rowcount == 1


def claim_execution(*, session: Session, execution_id: int) -> bool:
    """Take a PENDING run as PROCESSING; False when another delivery already took it."""
    claimed = _move_execution(
        session=session,
        execution_id=execution_id,
        from_statuses=(AssessmentStatus.PENDING,),
        values={"status": AssessmentStatus.PROCESSING},
    )
    session.commit()
    logger.info(f"[claim_execution] execution_id: {execution_id} | claimed: {claimed}")
    return claimed


def finish_execution(
    *,
    session: Session,
    execution_id: int,
    assessment_id: UUID,
    status: AssessmentStatus,
    state: BatchRunState,
    error_message: str | None,
) -> bool:
    """Record an unfinished run's outcome and its parent's status in one commit; False when another delivery already finished it."""
    finished = _move_execution(
        session=session,
        execution_id=execution_id,
        from_statuses=(AssessmentStatus.PENDING, AssessmentStatus.PROCESSING),
        values={"status": status, "execution": state, "error_message": error_message},
    )
    if finished:
        session.exec(
            update(Assessment)
            .where(col(Assessment.id) == assessment_id)
            .values(status=status, updated_at=now())
        )
    session.commit()
    logger.info(
        f"[finish_execution] execution_id: {execution_id} | status: {status} | "
        f"finished: {finished}"
    )
    return finished


def _batch_conditions(
    *,
    organization_id: int,
    project_id: int,
    assessment_id: UUID | None,
    config_id: UUID | None,
    config_version: int | None,
) -> list[ColumnElement[bool]]:
    """Filters shared by the list and its count: this project's BATCH rows."""
    conditions = [
        col(Assessment.method) == AssessmentMethod.BATCH,
        col(Assessment.organization_id) == organization_id,
        col(Assessment.project_id) == project_id,
    ]
    if assessment_id is not None:
        conditions.append(col(Assessment.id) == assessment_id)
    if config_id is not None:
        conditions.append(col(AssessmentRun.config_id) == config_id)
        if config_version is not None:
            conditions.append(col(AssessmentRun.config_version) == config_version)
    return conditions


def list_assessments_with_execution(
    *,
    session: Session,
    organization_id: int,
    project_id: int,
    assessment_id: UUID | None = None,
    config_id: UUID | None = None,
    config_version: int | None = None,
    limit: int,
    offset: int = 0,
) -> list[AssessmentListRow]:
    """BATCH assessments newest-first, with execution, submission name and stage keys.

    Metadata columns only; ``raiseload`` makes touching any other column an error, so
    ``input`` or the execution bag can never be pulled in by accident.
    """
    execution = col(AssessmentRun.execution)
    stage_progress = func.jsonb_build_object(
        literal_column("'stage'"),
        execution["stage"],
        literal_column("'stage_status'"),
        execution["stage_status"],
        literal_column("'stages'"),
        func.jsonb_path_query_array(
            execution, literal_column(f"'{PIPELINE_STAGES_PATH}'::jsonpath")
        ),
        type_=JSONB,
    )
    statement = (
        select(
            Assessment,
            AssessmentRun,
            col(AssessmentSubmission.name),
            stage_progress,
        )
        .options(
            load_only(*LIST_ASSESSMENT_COLUMNS, raiseload=True),
            load_only(*LIST_EXECUTION_COLUMNS, raiseload=True),
        )
        .outerjoin(
            AssessmentRun, col(AssessmentRun.assessment_id) == col(Assessment.id)
        )
        .outerjoin(
            AssessmentSubmission,
            col(AssessmentSubmission.id) == col(Assessment.submission_id),
        )
        .where(
            *_batch_conditions(
                organization_id=organization_id,
                project_id=project_id,
                assessment_id=assessment_id,
                config_id=config_id,
                config_version=config_version,
            )
        )
        .order_by(col(Assessment.inserted_at).desc(), col(Assessment.id).desc())
        .limit(limit)
        .offset(offset)
    )
    return cast(list[AssessmentListRow], list(session.exec(statement).all()))


def count_assessments(
    *,
    session: Session,
    organization_id: int,
    project_id: int,
    config_id: UUID | None = None,
    config_version: int | None = None,
) -> int:
    """Total BATCH rows under the same filters as ``list_assessments_with_execution``."""
    statement = (
        select(func.count())
        .select_from(Assessment)
        .outerjoin(
            AssessmentRun, col(AssessmentRun.assessment_id) == col(Assessment.id)
        )
        .where(
            *_batch_conditions(
                organization_id=organization_id,
                project_id=project_id,
                assessment_id=None,
                config_id=config_id,
                config_version=config_version,
            )
        )
    )
    return session.exec(statement).one()


def get_batch_detail_assessment(
    *, session: Session, assessment_id: UUID, organization_id: int, project_id: int
) -> Assessment:
    """The assessment row for the poll endpoint, without the legacy inline ``input``."""
    statement = (
        select(Assessment)
        .options(
            defer(cast(QueryableAttribute[object], Assessment.input), raiseload=True)
        )
        .where(col(Assessment.id) == assessment_id)
        .where(col(Assessment.organization_id) == organization_id)
        .where(col(Assessment.project_id) == project_id)
    )
    assessment = session.exec(statement).first()
    if not assessment:
        raise HTTPException(
            status_code=404,
            detail=f"Assessment {assessment_id} not found or not accessible",
        )
    return assessment


def get_stage_output_urls(*, session: Session, assessment_id: UUID) -> dict[str, str]:
    """Stage dump urls from the execution bag, read without loading the bag."""
    statement = select(col(AssessmentRun.execution)["stage_output_urls"]).where(
        col(AssessmentRun.assessment_id) == assessment_id
    )
    urls: dict[str, str] | None = session.exec(statement).first()
    return urls or {}


def _read_assessment_blob_row(
    *, session: Session, project_id: int, config_id: UUID, version: int
) -> JsonValue:
    parent = ConfigCrud(session=session, project_id=project_id).read_one(config_id)
    if parent is None:
        raise HTTPException(status_code=404, detail=f"Config {config_id} not found")
    if parent.tag != ConfigTag.ASSESSMENT:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Config {config_id} has tag '{parent.tag}' and cannot be "
                f"used for assessment. Only configs tagged 'ASSESSMENT' are allowed."
            ),
        )
    version_crud = ConfigVersionCrud(
        session=session,
        config_id=config_id,
        project_id=project_id,
        tag=ConfigTag.ASSESSMENT,
    )
    return version_crud.exists_or_raise(version_number=version).config_blob


def read_assessment_blob(
    *, session: Session, project_id: int, config_id: UUID, version: int
) -> AssessmentConfigBlob:
    """An ASSESSMENT config version, parsed; the raw blob is read from Redis after the first time."""
    raw = cache.get_or_set_json(
        config_blob_cache_key(
            project_id=project_id,
            config_id=config_id,
            version=version,
            tag=ConfigTag.ASSESSMENT,
        ),
        settings.CACHE_CONFIG_BLOB_TTL_SECONDS,
        lambda: _read_assessment_blob_row(
            session=session,
            project_id=project_id,
            config_id=config_id,
            version=version,
        ),
    )
    return AssessmentConfigBlob.model_validate(raw)


def is_config_version_active(
    *, session: Session, project_id: int, config_id: UUID, version: int
) -> bool:
    """Whether the config and its version exist and are not deleted; a cached blob cannot tell."""
    statement = (
        select(ConfigVersion.id)
        .join(Config, col(Config.id) == col(ConfigVersion.config_id))
        .where(col(Config.id) == config_id)
        .where(col(Config.project_id) == project_id)
        .where(col(Config.deleted_at).is_(None))
        .where(col(ConfigVersion.version) == version)
        .where(col(ConfigVersion.deleted_at).is_(None))
    )
    return session.exec(statement).first() is not None


def get_config_blob(
    *, session: Session, execution: AssessmentRun, project_id: int
) -> AssessmentConfigBlob:
    """The ASSESSMENT config version the run was submitted with, parsed."""
    return read_assessment_blob(
        session=session,
        project_id=project_id,
        config_id=execution.config_id,
        version=execution.config_version,
    )


def list_executions(*, session: Session, assessment_id: UUID) -> list[AssessmentRun]:
    statement = (
        select(AssessmentRun)
        .where(AssessmentRun.assessment_id == assessment_id)
        .order_by(AssessmentRun.id.asc())
    )
    return list(session.exec(statement).all())
