"""Duplicate-detection job: load, run both checks, store the results, deliver them."""

import logging
import re
from datetime import datetime
from typing import Any
from uuid import UUID

import redis
import sentry_sdk
from asgi_correlation_id import correlation_id
from fastapi import HTTPException
from google.auth import exceptions as google_auth_errors
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.instrumentation.utils import suppress_instrumentation
from pydantic import JsonValue, ValidationError
from sqlmodel import Session

from app.celery.utils import start_duplicate_detection
from app.core.config import settings
from app.core.db import engine
from app.core.telemetry import suppress_http_instrumentation
from app.core.telemetry.constants import (
    DUPLICATE_DETECTION_ASSESSMENT_ID,
    TENANT_ORG_ID,
    TENANT_PROJECT_ID,
)
from app.crud.assessment import api
from app.crud.assessment import duplicate_detection as crud
from app.crud.config import ConfigVersionCrud
from app.crud.credentials import get_credential_updated_at, get_provider_credential
from app.models.assessment import Assessment, AssessmentRun, AssessmentStatus
from app.models.assessment.duplicate_detection import (
    DetectionErrors,
    DetectionLevel,
    DetectionParams,
    DuplicateDetectionCreate,
    DuplicateDetectionPublic,
    DuplicateDetectionResult,
    LenientMatch,
    StrictVerdict,
)
from app.models.config.assessment_blob import AssessmentConfigBlob
from app.models.config.config import ConfigTag
from app.models.provider_credentials import Provider
from app.models.webhook_log import WebhookResourceTypeEnum
from app.services.assessment.duplicate_detection.detector import (
    INTERNAL_ERROR,
    DuplicateDetector,
    step_context,
)
from app.utils import create_callback_session, send_callback, validate_callback_url

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)

# Timeouts so a hung Redis fails fast into the database fallback instead of stalling the job.
_redis: redis.Redis = redis.from_url(
    settings.REDIS_URL,
    decode_responses=True,
    socket_timeout=settings.DEDUP_REDIS_TIMEOUT_SECONDS,
    socket_connect_timeout=settings.DEDUP_REDIS_TIMEOUT_SECONDS,
)

# Errors from the client's own Google GCP account (Gemini, Vertex RAG) carry these prefixes.
_CLIENT_ERROR_PREFIXES = ("[GOOGLE_GCP]", "[VERTEX]")
_ERROR_CODE = re.compile(r"\(code: ([^)]+)\)")

# Per worker process. A credential is kept with its row's updated_at, so a rotated key is re-read on the next job.
_credentials: dict[tuple[int, int, str], tuple[datetime, dict[str, Any]]] = {}
# Each detector with the credential it was built from, so a rotated SA key gets a new client.
_detectors: dict[tuple[int, int], tuple[dict[str, Any] | None, DuplicateDetector]] = {}


# One keep-alive session per worker process, so callback TLS is set up once per host, not per job.
_callbacks = create_callback_session(settings.DEDUP_CALLBACK_POOL_SIZE)


def _cached_credential(
    *, session: Session, org_id: int, project_id: int, provider: str
) -> dict[str, Any] | None:
    """A project's decrypted credential; decrypted again only when its row has changed since."""
    key = (org_id, project_id, provider)
    updated_at = get_credential_updated_at(
        session=session, org_id=org_id, project_id=project_id, provider=provider
    )

    if updated_at is None:
        _credentials.pop(key, None)
        return None

    cached = _credentials.get(key)
    if cached and cached[0] == updated_at:
        return cached[1]

    value = get_provider_credential(
        session=session, org_id=org_id, project_id=project_id, provider=provider
    )
    if not isinstance(value, dict):
        return None

    _credentials[key] = (updated_at, value)
    return value


def _detector_for(
    *, org_id: int, project_id: int, credentials: dict[str, Any] | None
) -> DuplicateDetector:
    """One detector per project per worker, rebuilt when the project's SA key changes."""
    key = (org_id, project_id)
    cached = _detectors.get(key)

    if cached and cached[0] is credentials:
        return cached[1]

    # The replaced detector is not closed: a job still running may be using it.
    detector = DuplicateDetector(DuplicateDetector.create_client(credentials or {}))
    _detectors[key] = (credentials, detector)

    return detector


def _config_blob(
    *, session: Session, run: AssessmentRun, project_id: int
) -> AssessmentConfigBlob:
    """The run's config version, from Redis when cached; a saved version never changes."""
    key = f"dedup:config:{project_id}:{run.config_id}:{run.config_version}"

    try:
        cached = _redis.get(key)
        if isinstance(cached, str):
            return AssessmentConfigBlob.model_validate_json(cached)
    # A value cached before a config schema change no longer validates; re-read and overwrite it.
    except (redis.RedisError, ValidationError):
        logger.warning(
            f"[_config_blob] Redis read failed or cached value is stale, using the database | key: {key}",
            exc_info=True,
        )

    blob = api.get_config_blob(session=session, execution=run, project_id=project_id)

    try:
        _redis.set(key, blob.model_dump_json())
    except redis.RedisError:
        logger.warning(f"[_config_blob] Redis write failed | key: {key}", exc_info=True)

    return blob


def _to_public(
    assessment: Assessment, runs: list[AssessmentRun]
) -> DuplicateDetectionPublic:
    """A job and its two runs as the API returns them."""
    by_level = {run.execution["level"]: run for run in runs}

    return DuplicateDetectionPublic(
        id=assessment.id,
        status=assessment.status,
        config={
            level: {"id": run.config_id, "version": run.config_version}
            for level, run in by_level.items()
        },
        request_metadata=assessment.input.get("request_metadata"),
        inserted_at=assessment.inserted_at,
        updated_at=assessment.updated_at,
        strict=by_level[DetectionLevel.STRICT].execution.get("result"),
        lenient=by_level[DetectionLevel.LENIENT].execution.get("result"),
        errors={level: run.error_message for level, run in by_level.items()},
    )


def _require_usable(level: str, config_blob: dict[str, JsonValue]) -> None:
    """422 unless the config can run a check: google-gcp, its params, and the output fields the check reads."""
    assessment = AssessmentConfigBlob.model_validate(config_blob).assessment

    try:
        if assessment is None or assessment.provider != Provider.GOOGLE_GCP:
            raise ValueError(f"it needs an assessment on {Provider.GOOGLE_GCP.value}")

        params = DetectionParams.model_validate(assessment.params)
        declared = params.json_output_schema.properties
        needed = StrictVerdict.model_fields
        where = ""

        if level == DetectionLevel.LENIENT:
            matches = declared.get("matches")
            declared = matches.items.properties if matches and matches.items else {}
            needed = LenientMatch.model_fields
            where = "matches[]."

        missing = [where + name for name in needed if name not in declared]

        if missing:
            raise ValueError(
                f"its json_output_schema must declare: {', '.join(missing)}"
            )

    except ValidationError as exc:
        fields = ", ".join(str(error["loc"][0]) for error in exc.errors())

        raise HTTPException(
            status_code=422,
            detail=f"The {level} config cannot run a duplicate check: "
            f"missing or invalid assessment params: {fields}",
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"The {level} config cannot run a duplicate check: {exc}",
        ) from exc


def submit(
    *,
    session: Session,
    request: DuplicateDetectionCreate,
    organization_id: int,
    project_id: int,
) -> DuplicateDetectionPublic:
    """Validate the request, store the job and hand it to Celery."""
    try:
        validate_callback_url(str(request.callback_url))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # This feature's queries are a few ms each; spans for them only bury its steps.
    with suppress_instrumentation():
        for level, ref in request.config:
            version = ConfigVersionCrud(
                session=session,
                config_id=ref.id,
                project_id=project_id,
                tag=ConfigTag.ASSESSMENT,
            ).exists_or_raise(version_number=ref.version)

            # Checked at submit so a broken config is a 422 now, not a failed webhook later.
            _require_usable(level, version.config_blob)

        assessment, runs = crud.create_assessment(
            session=session,
            request=request,
            organization_id=organization_id,
            project_id=project_id,
        )

        trace.get_current_span().set_attribute(
            DUPLICATE_DETECTION_ASSESSMENT_ID, str(assessment.id)
        )

    try:
        start_duplicate_detection(str(assessment.id), correlation_id.get() or "N/A")
    except Exception as exc:
        logger.error(
            f"[submit] Could not enqueue the job | assessment_id: {assessment.id}",
            exc_info=True,
        )
        api.update_status(
            session=session, obj=assessment, status=AssessmentStatus.FAILED
        )
        raise HTTPException(
            status_code=503,
            detail="Failed to dispatch the duplicate detection. Please retry.",
        ) from exc

    with suppress_instrumentation():
        return _to_public(assessment, runs)


def get_status(
    *, session: Session, assessment_id: UUID, organization_id: int, project_id: int
) -> DuplicateDetectionPublic:
    """A job's status and any results it has so far; 404 when it is not this project's."""
    with suppress_instrumentation():
        assessment = crud.get_assessment(
            session=session,
            assessment_id=assessment_id,
            organization_id=organization_id,
            project_id=project_id,
        )

        if assessment is None:
            raise HTTPException(
                status_code=404, detail=f"Duplicate detection {assessment_id} not found"
            )

        return _to_public(
            assessment,
            api.list_executions(session=session, assessment_id=assessment_id),
        )


def _store(
    *,
    session: Session,
    assessment: Assessment,
    runs: dict[str, AssessmentRun],
    result: DuplicateDetectionResult,
) -> AssessmentStatus:
    """Save both runs and the job's final status, which is decided by how many levels failed."""
    errors = [e for e in (result.errors.strict, result.errors.lenient) if e]
    span = trace.get_current_span()

    # One check failing still delivers the other's result (COMPLETED_WITH_ERRORS).
    if not errors:
        status = AssessmentStatus.COMPLETED
    elif len(errors) == len(DetectionLevel):
        status = AssessmentStatus.FAILED
    else:
        status = AssessmentStatus.COMPLETED_WITH_ERRORS

    span.set_attribute(DUPLICATE_DETECTION_ASSESSMENT_ID, str(assessment.id))
    span.set_attribute("duplicate_detection.status", status)
    span.set_attribute(TENANT_ORG_ID, str(assessment.organization_id))
    span.set_attribute(TENANT_PROJECT_ID, str(assessment.project_id))

    crud.save_result(
        session=session,
        assessment=assessment,
        status=status,
        outcomes=[
            (
                runs[DetectionLevel.STRICT],
                result.strict.model_dump() if result.strict else None,
                result.errors.strict,
            ),
            (
                runs[DetectionLevel.LENIENT],
                [match.model_dump() for match in result.lenient or []],
                result.errors.lenient,
            ),
        ],
    )

    return status


def _tag_job(assessment: Assessment) -> None:
    """Tag the task's Sentry scope with the job id and tenant, so a client's job id finds its error events."""
    # Celery runs each task in its own isolation scope, so these tags do not leak into the next job.
    sentry_sdk.set_tag(DUPLICATE_DETECTION_ASSESSMENT_ID, str(assessment.id))
    sentry_sdk.set_tag(TENANT_ORG_ID, str(assessment.organization_id))
    sentry_sdk.set_tag(TENANT_PROJECT_ID, str(assessment.project_id))


def _report_detection_errors(
    *, assessment: Assessment, errors: DetectionErrors
) -> None:
    """Raise each failed check as a Sentry issue, labelled client side (their GCP account) or Kaapi side."""
    for level, error in (
        (DetectionLevel.STRICT, errors.strict),
        (DetectionLevel.LENIENT, errors.lenient),
    ):
        if not error:
            continue

        side = "Client" if error.startswith(_CLIENT_ERROR_PREFIXES) else "Kaapi"
        match = _ERROR_CODE.search(error)
        code = match.group(1) if match else "unknown"

        with sentry_sdk.new_scope() as scope:
            scope.set_tag("duplicate_detection.error_side", side.lower())
            scope.set_tag("duplicate_detection.error_code", code)
            scope.set_tag(TENANT_ORG_ID, str(assessment.organization_id))
            scope.set_tag(TENANT_PROJECT_ID, str(assessment.project_id))
            # One issue per org, side and code, so a quota burst does not open an issue per job.
            scope.fingerprint = [
                "duplicate-detection",
                side,
                code,
                str(assessment.organization_id),
            ]
            logger.error(
                f"[_report_detection_errors] {side} side error (code: {code}) | "
                f"org: {assessment.organization_id}, project: {assessment.project_id}, "
                f"level: {level}, assessment_id: {assessment.id}, error: {error}"
            )


def _deliver(
    *,
    assessment_id: UUID,
    project_id: int,
    organization_id: int,
    request: dict[str, JsonValue],
    status: AssessmentStatus,
    result: DuplicateDetectionResult,
    webhook: dict[str, str] | None,
) -> None:
    """Send the stored outcome to the caller's callback URL."""
    client_metadata = request.get("request_metadata")
    # Its own step, so it shows after the checks instead of inside the task's span.
    token = otel_context.attach(step_context())

    try:
        with (
            tracer.start_as_current_span("duplicate_detection.send_callback"),
            suppress_http_instrumentation(),
        ):
            sent = send_callback(
                request["callback_url"],
                {
                    "success": status != AssessmentStatus.FAILED,
                    "data": {
                        "id": str(assessment_id),
                        "status": status,
                        **result.model_dump(),
                        "request_metadata": request.get("request_metadata"),
                    },
                    "error": None,
                    "metadata": None,
                },
                webhook_secret=webhook.get("webhook_secret") if webhook else None,
                resource_type=WebhookResourceTypeEnum.DUPLICATE_DETECTION,
                resource_id=str(assessment_id),
                project_id=project_id,
                organization_id=organization_id,
                request_metadata=(
                    client_metadata if isinstance(client_metadata, dict) else None
                ),
                session=_callbacks,
            )

    finally:
        otel_context.detach(token)

    if not sent:
        logger.error(
            f"[_deliver] Webhook delivery failed | assessment_id: {assessment_id}"
        )


def run_duplicate_detection(*, assessment_id: UUID) -> None:
    """Run a claimed job: one session, no connection held during the provider calls."""
    # No expiry on commit: the claimed rows are this worker's alone, so reloading them before _store is wasted queries.
    with suppress_instrumentation(), Session(engine, expire_on_commit=False) as session:
        # Only one worker can move the job out of PENDING, so a redelivered task never runs it twice.
        assessment = crud.claim_assessment(
            session=session,
            assessment_id=assessment_id,
            statuses=(AssessmentStatus.PENDING,),
        )

        if assessment is None:
            return

        _tag_job(assessment)

        request = assessment.input
        organization_id = assessment.organization_id
        project_id = assessment.project_id

        runs = {
            run.execution["level"]: run
            for run in api.list_executions(session=session, assessment_id=assessment_id)
        }

        webhook = _cached_credential(
            session=session,
            org_id=organization_id,
            project_id=project_id,
            provider=Provider.WEBHOOK_SECRET,
        )

        try:
            blobs = {
                level: _config_blob(session=session, run=run, project_id=project_id)
                for level, run in runs.items()
            }

            credentials = _cached_credential(
                session=session,
                org_id=organization_id,
                project_id=project_id,
                provider=Provider.GOOGLE_GCP,
            )

            # Ends the read transaction so the connection is free during the provider calls.
            session.commit()

            # A missing or malformed key is the project's setup, so the client is told what to fix.
            try:
                detector = _detector_for(
                    org_id=organization_id,
                    project_id=project_id,
                    credentials=credentials,
                )
            except (ValueError, google_auth_errors.GoogleAuthError) as exc:
                error = (
                    f"[GOOGLE_GCP] Google GCP credentials are missing or invalid "
                    f"(code: {type(exc).__name__}): {exc}"
                )
                result = DuplicateDetectionResult(
                    errors=DetectionErrors(strict=error, lenient=error)
                )
            else:
                result = detector.detect(
                    assessment_id=assessment_id,
                    query=request["query"],
                    strict=blobs[DetectionLevel.STRICT],
                    lenient=blobs[DetectionLevel.LENIENT],
                )

            _report_detection_errors(assessment=assessment, errors=result.errors)

        # Any failure still becomes a stored FAILED result and a webhook, so the caller is never left waiting.
        except Exception as exc:
            logger.error(
                f"[run_duplicate_detection] Internal error | {type(exc).__name__}: "
                f"{exc} | assessment_id: {assessment_id}",
                exc_info=True,
            )

            session.rollback()
            result = DuplicateDetectionResult(
                errors=DetectionErrors(strict=INTERNAL_ERROR, lenient=INTERNAL_ERROR)
            )

        status = _store(
            session=session, assessment=assessment, runs=runs, result=result
        )

    # Sent after the session closes, so a slow callback endpoint does not hold a DB connection.
    _deliver(
        assessment_id=assessment_id,
        project_id=project_id,
        organization_id=organization_id,
        request=request,
        status=status,
        result=result,
        webhook=webhook,
    )


def fail_interrupted(*, assessment_id: UUID) -> None:
    """Fail a job its worker left unfinished and deliver that outcome; no-op once it has a result."""
    with suppress_instrumentation(), Session(engine) as session:
        assessment = crud.claim_assessment(
            session=session,
            assessment_id=assessment_id,
            # PENDING too: the worker can die after taking the task but before claiming it.
            statuses=(AssessmentStatus.PENDING, AssessmentStatus.PROCESSING),
        )

        if assessment is None:
            return

        _tag_job(assessment)

        logger.error(
            f"[fail_interrupted] Duplicate detection worker stopped before finishing; "
            f"failing the job | assessment_id: {assessment_id}"
        )

        request = assessment.input
        organization_id = assessment.organization_id
        project_id = assessment.project_id

        runs = {
            run.execution["level"]: run
            for run in api.list_executions(session=session, assessment_id=assessment_id)
        }

        webhook = get_provider_credential(
            session=session,
            org_id=organization_id,
            project_id=project_id,
            provider=Provider.WEBHOOK_SECRET,
        )

        error = (
            "[KAAPI] Duplicate detection was interrupted before it finished. "
            "Retry the request; contact Kaapi if it persists."
        )

        result = DuplicateDetectionResult(
            errors=DetectionErrors(strict=error, lenient=error)
        )

        status = _store(
            session=session, assessment=assessment, runs=runs, result=result
        )

    _deliver(
        assessment_id=assessment_id,
        project_id=project_id,
        organization_id=organization_id,
        request=request,
        status=status,
        result=result,
        webhook=webhook,
    )
