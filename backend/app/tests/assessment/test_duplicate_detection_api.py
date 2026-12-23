"""Tests for the duplicate-detection endpoint, its job runner and its detector."""

import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
import redis
import requests
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from app.core.config import settings
from app.core.feature_flags import FeatureFlag
from app.crud.assessment import api
from app.crud.feature_flag import create_feature_flag
from app.models.assessment import (
    Assessment,
    AssessmentMethod,
    AssessmentRun,
    AssessmentStatus,
)
from app.models.config.assessment_blob import AssessmentConfigBlob
from app.models.config.config import ConfigTag
from app.tests.utils.auth import TestAuthContext
from app.tests.utils.test_data import create_test_config, OPENAI_DEFAULT_MODEL
from app.tests.utils.utils import random_lower_string
from app.utils import _post_callback, create_callback_session

URL = f"{settings.API_V1_STR}/assessments/duplicates"
SERVICE = "app.services.assessment.duplicate_detection.service"
CALLBACK = "https://hook.example.com/dedup"

STRICT_SCHEMA = {
    "type": "object",
    "properties": {
        "difference": {"type": "string"},
        "is_duplicate": {"type": "boolean"},
        "citation": {"type": "string", "nullable": True},
    },
    "required": ["difference", "is_duplicate", "citation"],
}
LENIENT_SCHEMA = {
    "type": "object",
    "properties": {
        "matches": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "score": {"type": "integer", "minimum": 1, "maximum": 5},
                    "citation": {"type": "string"},
                },
                "required": ["score", "citation"],
            },
        }
    },
    "required": ["matches"],
}


def _blob_dict(*, schema: dict, provider: str = "google-gcp", **params) -> dict:
    base = {
        "model": "gemini-3.8-flash",
        "instructions": "Compare the submission with the candidates.",
        "submission": "<new_submission>\n{query}\n</new_submission>",
        "knowledge_base_ids": ["projects/p/locations/l/ragCorpora/1"],
        "max_num_results": 5,
        "json_output_schema": schema,
    }
    base.update(params)
    return {
        "input_schema": {"query": {"type": "text"}},
        "assessment": {"provider": provider, "type": "text", "params": base},
    }


def _config(db: Session, project_id: int, blob: dict) -> dict:
    config = create_test_config(
        db,
        project_id=project_id,
        name=f"dedup-{random_lower_string()}",
        config_blob=AssessmentConfigBlob.model_validate(blob),
        tag=ConfigTag.ASSESSMENT,
    )
    return {"id": str(config.id), "version": 1}


def _body(strict: dict, lenient: dict, **overrides) -> dict:
    body = {
        "query": "Title: Rain alarm\nSolution: a rain sensor rings a buzzer",
        "config": {"strict": strict, "lenient": lenient},
        "callback_url": CALLBACK,
        "request_metadata": {"submission_id": "s-1"},
    }
    body.update(overrides)
    return body


@pytest.fixture(autouse=True)
def duplicate_detection_enabled(
    db: Session, user_api_key: TestAuthContext, superuser_api_key: TestAuthContext
) -> None:
    """The route is gated by the DUPLICATE_DETECTION flag; enable it for both test projects."""
    for auth in (user_api_key, superuser_api_key):
        create_feature_flag(
            session=db,
            key=FeatureFlag.DUPLICATE_DETECTION.value,
            organization_id=auth.organization_id,
            project_id=auth.project_id,
            enabled=True,
        )


@pytest.fixture
def configs(db: Session, user_api_key: TestAuthContext) -> tuple[dict, dict]:
    return (
        _config(db, user_api_key.project_id, _blob_dict(schema=STRICT_SCHEMA)),
        _config(db, user_api_key.project_id, _blob_dict(schema=LENIENT_SCHEMA)),
    )


@pytest.fixture
def dispatch():
    # The callback guard resolves DNS; the broker is external. Neither is under test here.
    with (
        patch(f"{SERVICE}.validate_callback_url"),
        patch(f"{SERVICE}.start_duplicate_detection", return_value="task-1") as start,
    ):
        yield start


class TestSubmitRoute:
    def test_valid_request_is_accepted_and_stored_as_one_job_with_two_runs(
        self,
        client: TestClient,
        db: Session,
        user_api_key_header: dict[str, str],
        configs: tuple[dict, dict],
        dispatch,
    ) -> None:
        strict, lenient = configs
        resp = client.post(
            URL, headers=user_api_key_header, json=_body(strict, lenient)
        )

        assert resp.status_code == 202
        data = resp.json()["data"]
        assert data["status"] == "PENDING"
        assert data["strict"] is None and data["lenient"] is None
        assert data["config"] == {"strict": strict, "lenient": lenient}
        assert data["request_metadata"] == {"submission_id": "s-1"}

        job = db.get(Assessment, data["id"])
        assert job.method == AssessmentMethod.DUPLICATE_DETECTION
        assert job.input["callback_url"] == CALLBACK
        runs = api.list_executions(session=db, assessment_id=job.id)
        assert sorted(run.execution["level"] for run in runs) == ["lenient", "strict"]
        assert dispatch.call_args.args[0] == data["id"]

    def test_unknown_config_is_404(
        self, client: TestClient, user_api_key_header, configs, dispatch
    ) -> None:
        strict, lenient = configs
        missing = {"id": str(uuid4()), "version": 1}

        resp = client.post(
            URL, headers=user_api_key_header, json=_body(missing, lenient)
        )

        assert resp.status_code == 404
        dispatch.assert_not_called()

    def test_another_projects_config_is_404(
        self,
        client: TestClient,
        db: Session,
        user_api_key_header,
        superuser_api_key: TestAuthContext,
        configs,
        dispatch,
    ) -> None:
        _, lenient = configs
        foreign = _config(
            db, superuser_api_key.project_id, _blob_dict(schema=STRICT_SCHEMA)
        )

        resp = client.post(
            URL, headers=user_api_key_header, json=_body(foreign, lenient)
        )

        assert resp.status_code == 404

    @pytest.mark.parametrize(
        ("blob", "message"),
        [
            (
                _blob_dict(schema=STRICT_SCHEMA, knowledge_base_ids=[]),
                "knowledge_base_ids",
            ),
            (
                _blob_dict(
                    schema=STRICT_SCHEMA,
                    knowledge_base_ids=[
                        "projects/p/locations/evil.example#/ragCorpora/1"
                    ],
                ),
                "knowledge_base_ids",
            ),
            (
                _blob_dict(schema=STRICT_SCHEMA, max_num_results=None),
                "max_num_results",
            ),
            (
                _blob_dict(
                    schema=STRICT_SCHEMA, provider="openai", model=OPENAI_DEFAULT_MODEL
                ),
                "google-gcp",
            ),
            (
                _blob_dict(
                    schema={
                        "type": "object",
                        "properties": {"is_duplicate": {"type": "boolean"}},
                    }
                ),
                "must declare: citation",
            ),
        ],
        ids=[
            "empty-corpus-list",
            "corpus-path-with-bad-location",
            "no-candidate-count",
            "wrong-provider",
            "no-citation",
        ],
    )
    def test_strict_config_that_cannot_run_the_check_is_422(
        self,
        client: TestClient,
        db: Session,
        user_api_key: TestAuthContext,
        user_api_key_header,
        configs,
        dispatch,
        blob: dict,
        message: str,
    ) -> None:
        _, lenient = configs
        strict = _config(db, user_api_key.project_id, blob)

        resp = client.post(
            URL, headers=user_api_key_header, json=_body(strict, lenient)
        )

        assert resp.status_code == 422
        assert resp.json()["error"].startswith("The strict config cannot run")
        assert message in resp.json()["error"]
        dispatch.assert_not_called()

    def test_lenient_config_without_a_match_score_is_422(
        self,
        client: TestClient,
        db: Session,
        user_api_key: TestAuthContext,
        user_api_key_header,
        configs,
        dispatch,
    ) -> None:
        strict, _ = configs
        no_score = {
            "type": "object",
            "properties": {
                "matches": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"citation": {"type": "string"}},
                    },
                }
            },
        }
        lenient = _config(db, user_api_key.project_id, _blob_dict(schema=no_score))

        resp = client.post(
            URL, headers=user_api_key_header, json=_body(strict, lenient)
        )

        assert resp.status_code == 422
        assert "matches[].score" in resp.json()["error"]

    def test_strict_config_used_as_lenient_is_422(
        self, client: TestClient, user_api_key_header, configs, dispatch
    ) -> None:
        strict, _ = configs

        resp = client.post(URL, headers=user_api_key_header, json=_body(strict, strict))

        assert resp.status_code == 422
        assert resp.json()["error"].startswith("The lenient config cannot run")

    def test_extra_output_fields_are_allowed(
        self, client: TestClient, user_api_key_header, configs, dispatch
    ) -> None:
        # STRICT_SCHEMA carries `difference`, a field the check never reads.
        strict, lenient = configs

        resp = client.post(
            URL, headers=user_api_key_header, json=_body(strict, lenient)
        )

        assert resp.status_code == 202

    @pytest.mark.parametrize(
        "callback", ["http://hook.example.com/dedup", "https://127.0.0.1/dedup"]
    )
    def test_unsafe_callback_url_is_422(
        self, client: TestClient, user_api_key_header, configs, callback: str
    ) -> None:
        strict, lenient = configs

        with patch(f"{SERVICE}.start_duplicate_detection") as start:
            resp = client.post(
                URL,
                headers=user_api_key_header,
                json=_body(strict, lenient, callback_url=callback),
            )

        assert resp.status_code == 422
        start.assert_not_called()

    def test_empty_query_is_422(
        self, client: TestClient, user_api_key_header, configs, dispatch
    ) -> None:
        strict, lenient = configs

        resp = client.post(
            URL, headers=user_api_key_header, json=_body(strict, lenient, query="")
        )

        assert resp.status_code == 422

    def test_missing_api_key_is_401(
        self, client: TestClient, configs, dispatch
    ) -> None:
        strict, lenient = configs

        resp = client.post(URL, json=_body(strict, lenient))

        assert resp.status_code == 401

    def test_dispatch_failure_is_503_and_fails_the_job(
        self,
        client: TestClient,
        db: Session,
        user_api_key: TestAuthContext,
        user_api_key_header,
        configs,
        dispatch,
    ) -> None:
        strict, lenient = configs
        dispatch.side_effect = RuntimeError("broker down")

        resp = client.post(
            URL, headers=user_api_key_header, json=_body(strict, lenient)
        )

        assert resp.status_code == 503
        job = db.exec(
            select(Assessment)
            .where(Assessment.project_id == user_api_key.project_id)
            .where(Assessment.method == AssessmentMethod.DUPLICATE_DETECTION)
            .order_by(Assessment.inserted_at.desc())
        ).first()
        assert job.status == AssessmentStatus.FAILED


class TestStatusRoute:
    def _submit(self, client, headers, configs) -> str:
        strict, lenient = configs
        with (
            patch(f"{SERVICE}.validate_callback_url"),
            patch(f"{SERVICE}.start_duplicate_detection"),
        ):
            return client.post(
                URL, headers=headers, json=_body(strict, lenient)
            ).json()["data"]["id"]

    def test_returns_the_job(
        self, client: TestClient, user_api_key_header, configs
    ) -> None:
        job_id = self._submit(client, user_api_key_header, configs)

        resp = client.get(f"{URL}/{job_id}", headers=user_api_key_header)

        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data["id"] == job_id
        assert data["status"] == "PENDING"
        assert data["errors"] == {"strict": None, "lenient": None}

    def test_another_projects_job_is_404(
        self,
        client: TestClient,
        user_api_key_header,
        superuser_api_key: TestAuthContext,
        configs,
    ) -> None:
        job_id = self._submit(client, user_api_key_header, configs)

        resp = client.get(
            f"{URL}/{job_id}", headers={"X-API-KEY": superuser_api_key.key}
        )

        assert resp.status_code == 404

    def test_an_assessment_of_another_method_is_404(
        self,
        client: TestClient,
        db: Session,
        user_api_key: TestAuthContext,
        user_api_key_header,
    ) -> None:
        other = api.create_assessment(
            session=db,
            method=AssessmentMethod.RESPONSE,
            input={"data": {"a": "one"}},
            organization_id=user_api_key.organization_id,
            project_id=user_api_key.project_id,
        )

        resp = client.get(f"{URL}/{other.id}", headers=user_api_key_header)

        assert resp.status_code == 404

    def test_unknown_id_is_404(self, client: TestClient, user_api_key_header) -> None:
        resp = client.get(f"{URL}/{uuid4()}", headers=user_api_key_header)

        assert resp.status_code == 404


class _SessionCtx:
    """Hands the service the test's transactional session instead of a new connection."""

    def __init__(self, session: Session):
        self._session = session

    def __enter__(self) -> Session:
        return self._session

    def __exit__(self, *_exc) -> bool:
        return False


def _seed_job(db: Session, auth: TestAuthContext, status: AssessmentStatus) -> UUID:
    from app.crud.assessment import duplicate_detection as crud
    from app.models.assessment.duplicate_detection import DuplicateDetectionCreate

    strict = _config(db, auth.project_id, _blob_dict(schema=STRICT_SCHEMA))
    lenient = _config(db, auth.project_id, _blob_dict(schema=LENIENT_SCHEMA))
    job, _ = crud.create_assessment(
        session=db,
        request=DuplicateDetectionCreate.model_validate(_body(strict, lenient)),
        organization_id=auth.organization_id,
        project_id=auth.project_id,
    )
    if status != AssessmentStatus.PENDING:
        api.update_status(session=db, obj=job, status=status)
    return job.id


def _result(*, strict=None, lenient=None, strict_error=None, lenient_error=None):
    from app.models.assessment.duplicate_detection import (
        DetectionErrors,
        DuplicateDetectionResult,
    )

    return DuplicateDetectionResult(
        strict=strict,
        lenient=lenient,
        errors=DetectionErrors(strict=strict_error, lenient=lenient_error),
    )


class _FakeDetector:
    """Stands in for the Vertex calls; returns or raises what the test sets."""

    outcome: object = None

    def __init__(self, _client) -> None:
        pass

    @staticmethod
    def create_client(_credentials) -> None:
        return None

    def detect(self, **_):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome

    def close(self) -> None:
        pass


@pytest.fixture
def worker(db: Session):
    """Runs the worker functions against the test session; collects the webhooks they send."""
    from app.services.assessment.duplicate_detection import service

    sent: list[dict] = []
    _FakeDetector.outcome = None

    def _capture(url, payload, webhook_secret=None, **log_kwargs):
        sent.append(
            {
                "url": url,
                "payload": payload,
                "secret": webhook_secret,
                "session": log_kwargs.get("session"),
            }
        )
        return True

    with (
        patch.object(service, "Session", lambda _engine, **_kwargs: _SessionCtx(db)),
        patch.object(service, "DuplicateDetector", _FakeDetector),
        patch.object(service, "send_callback", side_effect=_capture),
    ):
        yield SimpleNamespace(service=service, sent=sent)


def _runs(db: Session, job_id) -> dict[str, AssessmentRun]:
    return {
        run.execution["level"]: run
        for run in api.list_executions(session=db, assessment_id=job_id)
    }


class TestRunJob:
    def test_both_levels_succeed(self, db: Session, user_api_key, worker) -> None:
        from app.models.assessment.duplicate_detection import (
            LenientMatch,
            StrictVerdict,
        )

        job_id = _seed_job(db, user_api_key, AssessmentStatus.PENDING)
        _FakeDetector.outcome = _result(
            strict=StrictVerdict(
                is_duplicate=True, citation="CID: 7\nTitle: Rain alarm"
            ),
            lenient=[LenientMatch(score=4, citation="CID: 9\nTitle: Drying rack")],
        )

        worker.service.run_duplicate_detection(assessment_id=job_id)

        assert db.get(Assessment, job_id).status == AssessmentStatus.COMPLETED
        runs = _runs(db, job_id)
        assert runs["strict"].execution["result"] == {
            "is_duplicate": True,
            "citation": "CID: 7\nTitle: Rain alarm",
        }
        assert runs["lenient"].execution["result"] == [
            {"score": 4, "citation": "CID: 9\nTitle: Drying rack"}
        ]
        assert [run.status for run in runs.values()] == [AssessmentStatus.COMPLETED] * 2

        [webhook] = worker.sent
        assert webhook["url"] == CALLBACK
        assert webhook["session"] is worker.service._callbacks
        payload = webhook["payload"]
        assert payload["success"] is True
        assert payload["data"]["id"] == str(job_id)
        assert payload["data"]["status"] == AssessmentStatus.COMPLETED
        assert payload["data"]["strict"]["is_duplicate"] is True
        assert payload["data"]["lenient"][0]["score"] == 4
        assert payload["data"]["request_metadata"] == {"submission_id": "s-1"}

    def test_one_level_failing_still_delivers_the_other(
        self, db: Session, user_api_key, worker
    ) -> None:
        from app.models.assessment.duplicate_detection import StrictVerdict

        job_id = _seed_job(db, user_api_key, AssessmentStatus.PENDING)
        _FakeDetector.outcome = _result(
            strict=StrictVerdict(is_duplicate=False),
            lenient_error="[VERTEX] Corpus search failed (code: 404).",
        )

        worker.service.run_duplicate_detection(assessment_id=job_id)

        assert (
            db.get(Assessment, job_id).status == AssessmentStatus.COMPLETED_WITH_ERRORS
        )
        runs = _runs(db, job_id)
        assert runs["strict"].status == AssessmentStatus.COMPLETED
        assert runs["lenient"].status == AssessmentStatus.FAILED
        assert runs["lenient"].error_message.startswith("[VERTEX]")
        payload = worker.sent[0]["payload"]
        assert payload["success"] is True
        assert payload["data"]["strict"] == {"is_duplicate": False, "citation": None}
        assert payload["data"]["errors"]["lenient"].startswith("[VERTEX]")

    def test_both_levels_failing_fails_the_job(
        self, db: Session, user_api_key, worker
    ) -> None:
        job_id = _seed_job(db, user_api_key, AssessmentStatus.PENDING)
        _FakeDetector.outcome = _result(strict_error="boom", lenient_error="boom")

        worker.service.run_duplicate_detection(assessment_id=job_id)

        assert db.get(Assessment, job_id).status == AssessmentStatus.FAILED
        assert worker.sent[0]["payload"]["success"] is False

    def test_missing_credentials_tell_the_client_what_to_fix(
        self, db: Session, user_api_key, worker
    ) -> None:
        job_id = _seed_job(db, user_api_key, AssessmentStatus.PENDING)

        with patch.object(
            worker.service,
            "_detector_for",
            side_effect=ValueError("Google GCP credentials missing"),
        ):
            worker.service.run_duplicate_detection(assessment_id=job_id)

        assert db.get(Assessment, job_id).status == AssessmentStatus.FAILED
        errors = worker.sent[0]["payload"]["data"]["errors"]
        assert (
            errors["strict"]
            == errors["lenient"]
            == (
                "[GOOGLE_GCP] Google GCP credentials are missing or invalid "
                "(code: ValueError): Google GCP credentials missing"
            )
        )

    def test_unexpected_error_fails_both_levels_and_is_delivered(
        self, db: Session, user_api_key, worker
    ) -> None:
        job_id = _seed_job(db, user_api_key, AssessmentStatus.PENDING)
        _FakeDetector.outcome = KeyError("knowledge_base_ids")

        worker.service.run_duplicate_detection(assessment_id=job_id)

        assert db.get(Assessment, job_id).status == AssessmentStatus.FAILED
        errors = worker.sent[0]["payload"]["data"]["errors"]
        assert errors["strict"] == errors["lenient"] == worker.service.INTERNAL_ERROR
        assert "knowledge_base_ids" not in errors["strict"]

    @pytest.mark.parametrize(
        "status",
        [
            AssessmentStatus.PROCESSING,
            AssessmentStatus.COMPLETED,
            AssessmentStatus.FAILED,
        ],
    )
    def test_a_job_that_is_not_pending_is_left_alone(
        self, db: Session, user_api_key, worker, status: AssessmentStatus
    ) -> None:
        # A second delivery of the same task must not run or report the job again.
        job_id = _seed_job(db, user_api_key, status)
        _FakeDetector.outcome = _result(strict_error="must not run", lenient_error="x")

        worker.service.run_duplicate_detection(assessment_id=job_id)

        assert db.get(Assessment, job_id).status == status
        assert worker.sent == []


class TestFailInterrupted:
    @pytest.mark.parametrize(
        "status", [AssessmentStatus.PENDING, AssessmentStatus.PROCESSING]
    )
    def test_an_unfinished_job_is_failed_and_reported(
        self, db: Session, user_api_key, worker, status: AssessmentStatus
    ) -> None:
        job_id = _seed_job(db, user_api_key, status)

        worker.service.fail_interrupted(assessment_id=job_id)

        assert db.get(Assessment, job_id).status == AssessmentStatus.FAILED
        runs = _runs(db, job_id)
        assert all("interrupted" in run.error_message for run in runs.values())
        [webhook] = worker.sent
        assert webhook["payload"]["success"] is False
        assert webhook["payload"]["data"]["status"] == AssessmentStatus.FAILED

    @pytest.mark.parametrize(
        "status",
        [
            AssessmentStatus.COMPLETED,
            AssessmentStatus.COMPLETED_WITH_ERRORS,
            AssessmentStatus.FAILED,
        ],
    )
    def test_a_finished_job_keeps_its_result(
        self, db: Session, user_api_key, worker, status: AssessmentStatus
    ) -> None:
        job_id = _seed_job(db, user_api_key, status)

        worker.service.fail_interrupted(assessment_id=job_id)

        assert db.get(Assessment, job_id).status == status
        assert worker.sent == []


class TestDispatch:
    def test_the_job_is_enqueued_with_a_failure_handler(self) -> None:
        from app.celery.utils import start_duplicate_detection

        with patch(
            "app.celery.tasks.job_execution.run_duplicate_detection.apply_async"
        ) as apply_async:
            apply_async.return_value = SimpleNamespace(id="task-1")
            task_id = start_duplicate_detection("job-1", "trace-1")

        assert task_id == "task-1"
        kwargs = apply_async.call_args.kwargs
        assert kwargs["kwargs"] == {"assessment_id": "job-1", "trace_id": "trace-1"}
        handler = kwargs["link_error"]
        assert handler.task == "app.celery.tasks.job_execution.fail_duplicate_detection"
        assert handler.kwargs["assessment_id"] == "job-1"


DETECTOR = "app.services.assessment.duplicate_detection.detector"


def _search_response(*contexts: tuple[str, str]) -> SimpleNamespace:
    payload = {
        "contexts": {
            "contexts": [{"sourceUri": uri, "text": text} for uri, text in contexts]
        }
    }
    return SimpleNamespace(json=lambda: payload, raise_for_status=lambda: None)


@pytest.fixture
def detector():
    """A detector whose corpus search and model call are stubbed per test."""
    from app.services.assessment.duplicate_detection.detector import DuplicateDetector

    with (
        patch(f"{DETECTOR}.build_gcp_sa_credentials"),
        patch(f"{DETECTOR}.AuthorizedSession") as http,
    ):
        built = DuplicateDetector(
            SimpleNamespace(sa_info={"type": "service_account"}, genai=None)
        )
        built.http = http.return_value
        yield built


def _answer(detector, text: str | None, error: str | None = None) -> None:
    response = (
        None
        if text is None
        else SimpleNamespace(
            usage=None,
            response=SimpleNamespace(
                model=None,
                output=SimpleNamespace(content=SimpleNamespace(value=text)),
            ),
        )
    )
    detector._call_model = lambda *_: (response, error)


def _level_blob(schema: dict) -> AssessmentConfigBlob:
    return AssessmentConfigBlob.model_validate(_blob_dict(schema=schema))


class TestSearch:
    def test_chunks_of_one_entry_are_merged_in_rank_order(self, detector) -> None:
        detector.http.post.return_value = _search_response(
            ("gs://b/a.txt", "CID: 1\nTitle: A"),
            ("gs://b/b.txt", "CID: 2\nTitle: B"),
            ("gs://b/a.txt", "Solution: rest of A"),
        )

        found, error = detector.search(
            ["projects/p/locations/asia-south1/ragCorpora/1"], "q", 5, uuid4()
        )

        assert error is None
        assert found == ["CID: 1\nTitle: A\nSolution: rest of A", "CID: 2\nTitle: B"]
        assert (
            "asia-south1-aiplatform.googleapis.com"
            in detector.http.post.call_args.args[0]
        )

    def test_non_region_corpus_location_is_not_called(self, detector) -> None:
        found, error = detector.search(
            ["projects/p/locations/evil.example#/ragCorpora/1"], "q", 5, uuid4()
        )

        assert found == []
        assert "location" in error
        detector.http.post.assert_not_called()

    def test_unreachable_vertex_is_a_kaapi_error(self, detector) -> None:
        detector.http.post.side_effect = requests.ConnectionError("down")

        found, error = detector.search(
            ["projects/p/locations/l/ragCorpora/1"], "q", 5, uuid4()
        )

        assert found == []
        assert error.startswith(
            "[KAAPI] Kaapi could not reach Vertex corpus search (code: ConnectionError)"
        )
        assert "down" not in error

    def test_unreachable_token_endpoint_is_a_kaapi_error(self, detector) -> None:
        from google.auth.exceptions import TransportError

        detector.http.post.side_effect = TransportError("proxy refused")

        _, error = detector.search(
            ["projects/p/locations/l/ragCorpora/1"], "q", 5, uuid4()
        )

        assert error.startswith(
            "[KAAPI] Kaapi could not reach Vertex corpus search (code: TransportError)"
        )
        assert "proxy refused" not in error

    def test_service_account_auth_failure_is_a_vertex_error(self, detector) -> None:
        from google.auth.exceptions import RefreshError

        detector.http.post.side_effect = RefreshError("invalid_grant")

        _, error = detector.search(
            ["projects/p/locations/l/ragCorpora/1"], "q", 5, uuid4()
        )

        assert (
            error == "[VERTEX] Corpus search failed (code: RefreshError): invalid_grant"
        )

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            (
                '{"error": {"status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded"}}',
                "(code: 429): RESOURCE_EXHAUSTED: Quota exceeded",
            ),
            (
                "<!DOCTYPE html><title>Error 404</title>",
                "(code: 429): Too Many Requests",
            ),
        ],
    )
    def test_vertex_error_reaches_the_client_unchanged(
        self, detector, body: str, expected: str
    ) -> None:
        response = requests.Response()
        response.status_code = 429
        response._content = body.encode()
        response.reason = "Too Many Requests"
        detector.http.post.return_value = response

        found, error = detector.search(
            ["projects/p/locations/l/ragCorpora/1"], "q", 5, uuid4()
        )

        assert found == []
        assert error == f"[VERTEX] Corpus search failed {expected}"


class TestCallModel:
    def _call(self, detector, exc: Exception) -> tuple[object, str | None]:
        def _raise(**_):
            raise exc

        detector._execute_text = _raise
        return detector._call_model({}, "prompt", "google-gcp", uuid4())

    def test_returns_the_model_response(self, detector) -> None:
        detector._execute_text = lambda **_: ("response", None)

        assert detector._call_model({}, "p", "google-gcp", uuid4()) == (
            "response",
            None,
        )

    @pytest.mark.parametrize(
        ("code", "body", "expected"),
        [
            (
                429,
                {
                    "error": {
                        "message": "Quota exceeded",
                        "status": "RESOURCE_EXHAUSTED",
                    }
                },
                "(code: 429): RESOURCE_EXHAUSTED: Quota exceeded",
            ),
            (500, {"message": "boom"}, "(code: 500): boom"),
        ],
    )
    def test_google_error_reaches_the_client_unchanged(
        self, detector, code: int, body: dict, expected: str
    ) -> None:
        from google.genai import errors as genai_errors

        response, error = self._call(detector, genai_errors.APIError(code, body))

        assert response is None
        assert error == f"[GOOGLE_GCP] Gemini call failed {expected}"

    def test_unreachable_gemini_is_a_kaapi_error(self, detector) -> None:
        import httpx

        _, error = self._call(detector, httpx.ConnectError("connection refused"))

        assert error.startswith(
            "[KAAPI] Kaapi could not reach Gemini (code: ConnectError)"
        )
        assert "connection refused" not in error

    def test_unreachable_token_endpoint_is_a_kaapi_error(self, detector) -> None:
        from google.auth.exceptions import TransportError

        _, error = self._call(detector, TransportError("proxy refused"))

        assert error.startswith(
            "[KAAPI] Kaapi could not reach Gemini (code: TransportError)"
        )
        assert "proxy refused" not in error

    def test_service_account_auth_failure_is_a_google_error(self, detector) -> None:
        from google.auth.exceptions import RefreshError

        _, error = self._call(detector, RefreshError("invalid_grant"))

        assert (
            error
            == "[GOOGLE_GCP] Gemini call failed (code: RefreshError): invalid_grant"
        )

    def test_needs_a_service_account_key(self) -> None:
        from app.services.assessment.duplicate_detection.detector import (
            DuplicateDetector,
        )

        with pytest.raises(ValueError, match="sa_key"):
            DuplicateDetector(SimpleNamespace(sa_info=None, genai=None))

    def test_kaapi_bug_hides_its_details(self, detector) -> None:
        from app.services.assessment.duplicate_detection.detector import INTERNAL_ERROR

        response, error = self._call(detector, KeyError("output_schema"))

        assert response is None
        assert error == INTERNAL_ERROR
        assert "output_schema" not in error


class TestCheckStrict:
    def _with_candidates(self, detector, *texts: str) -> None:
        detector.http.post.return_value = _search_response(
            *[(f"gs://b/{i}", text) for i, text in enumerate(texts)]
        )

    def test_the_cited_tag_is_replaced_by_the_corpus_entry(self, detector) -> None:
        self._with_candidates(
            detector, "CID: 1\nTitle: Fan", "CID: 2\nTitle: Rain alarm"
        )
        _answer(
            detector, '{"difference": "none", "is_duplicate": true, "citation": "C2"}'
        )

        verdict, error = detector.check_strict(
            _level_blob(STRICT_SCHEMA), "rain alarm", uuid4()
        )

        assert error is None
        assert verdict.model_dump() == {
            "is_duplicate": True,
            "citation": "CID: 2\nTitle: Rain alarm",
        }

    def test_not_a_duplicate_has_no_citation(self, detector) -> None:
        self._with_candidates(detector, "CID: 1\nTitle: Fan")
        _answer(
            detector, '{"difference": "x", "is_duplicate": false, "citation": "C1"}'
        )

        verdict, error = detector.check_strict(_level_blob(STRICT_SCHEMA), "q", uuid4())

        assert error is None
        assert verdict.model_dump() == {"is_duplicate": False, "citation": None}

    def test_a_tag_that_was_never_offered_is_an_error(self, detector) -> None:
        self._with_candidates(detector, "CID: 1\nTitle: Fan")
        _answer(detector, '{"difference": "x", "is_duplicate": true, "citation": "C9"}')

        verdict, error = detector.check_strict(_level_blob(STRICT_SCHEMA), "q", uuid4())

        assert verdict is None
        assert "strict check did not match the expected shape" in error

    def test_no_candidates_is_not_a_duplicate_without_asking_the_model(
        self, detector
    ) -> None:
        self._with_candidates(detector)
        detector._call_model = lambda *_: pytest.fail("the model must not be called")

        verdict, error = detector.check_strict(_level_blob(STRICT_SCHEMA), "q", uuid4())

        assert (verdict.is_duplicate, error) == (False, None)

    def test_a_search_failure_is_the_level_error(self, detector) -> None:
        import requests

        detector.http.post.side_effect = requests.Timeout("slow")
        detector._call_model = lambda *_: pytest.fail("the model must not be called")

        verdict, error = detector.check_strict(_level_blob(STRICT_SCHEMA), "q", uuid4())

        assert verdict is None
        assert error.startswith("[KAAPI] Kaapi could not reach Vertex corpus search")

    def test_a_model_failure_is_the_level_error(self, detector) -> None:
        self._with_candidates(detector, "CID: 1\nTitle: Fan")
        _answer(detector, None, error="[GOOGLE_GCP] Resource not found (code: 404)")

        verdict, error = detector.check_strict(_level_blob(STRICT_SCHEMA), "q", uuid4())

        assert verdict is None
        assert error == "[GOOGLE_GCP] Resource not found (code: 404)"


class TestCheckLenient:
    def test_matches_are_ranked_and_a_repeated_entry_keeps_its_best_score(
        self, detector
    ) -> None:
        detector.http.post.return_value = _search_response(
            ("gs://b/1", "CID: 1\nTitle: A"),
            ("gs://b/2", "CID: 2\nTitle: B"),
            ("gs://b/3", "CID: 3\nTitle: C"),
        )
        _answer(
            detector,
            '{"matches": [{"score": 4, "citation": "C1"}, {"score": 5, "citation": "C3"},'
            ' {"score": 2, "citation": "C1"}]}',
        )

        matches, error = detector.check_lenient(
            _level_blob(LENIENT_SCHEMA), "q", uuid4()
        )

        assert error is None
        assert [m.model_dump() for m in matches] == [
            {"score": 5, "citation": "CID: 3\nTitle: C"},
            {"score": 4, "citation": "CID: 1\nTitle: A"},
        ]

    def test_a_score_outside_one_to_five_is_an_error(self, detector) -> None:
        detector.http.post.return_value = _search_response(("gs://b/1", "CID: 1"))
        _answer(detector, '{"matches": [{"score": 9, "citation": "C1"}]}')

        matches, error = detector.check_lenient(
            _level_blob(LENIENT_SCHEMA), "q", uuid4()
        )

        assert matches is None
        assert "lenient check did not match the expected shape" in error


class TestDetect:
    def test_runs_both_levels_and_keeps_their_errors_apart(self, detector) -> None:
        from app.models.assessment.duplicate_detection import StrictVerdict

        detector.check_strict = lambda *_: (
            StrictVerdict(is_duplicate=False),
            None,
        )
        detector.check_lenient = lambda *_: (None, "lenient broke")

        result = detector.detect(
            assessment_id=uuid4(),
            query="q",
            strict=_level_blob(STRICT_SCHEMA),
            lenient=_level_blob(LENIENT_SCHEMA),
        )

        assert result.strict.is_duplicate is False
        assert result.lenient is None
        assert result.errors.model_dump() == {
            "strict": None,
            "lenient": "lenient broke",
        }


class TestCredentialCache:
    @pytest.fixture(autouse=True)
    def service(self):
        from app.services.assessment.duplicate_detection import service

        service._credentials.clear()
        yield service
        service._credentials.clear()

    def _read(self, service):
        return service._cached_credential(
            session=None, org_id=1, project_id=1, provider="google-gcp"
        )

    def test_a_credential_is_decrypted_again_only_when_its_row_changes(
        self, service
    ) -> None:
        first, changed = datetime(2026, 1, 1), datetime(2026, 1, 2)

        with (
            patch.object(
                service,
                "get_credential_updated_at",
                side_effect=[first, first, changed],
            ),
            patch.object(
                service,
                "get_provider_credential",
                side_effect=[{"key": "old"}, {"key": "new"}],
            ) as decrypt,
        ):
            values = [self._read(service) for _ in range(3)]

        assert values == [{"key": "old"}, {"key": "old"}, {"key": "new"}]
        assert decrypt.call_count == 2

    def test_a_credential_that_is_not_an_object_is_none(self, service) -> None:
        with (
            patch.object(
                service, "get_credential_updated_at", return_value=datetime(2026, 1, 1)
            ),
            patch.object(service, "get_provider_credential", return_value="raw"),
        ):
            assert self._read(service) is None


class _FakeRedis:
    """Dict-backed stand-in for the worker's Redis client; can fail every call."""

    def __init__(self, *, fail: bool = False) -> None:
        self.store: dict[str, str] = {}
        self.fail = fail

    def get(self, key: str) -> str | None:
        if self.fail:
            raise redis.RedisError("down")
        return self.store.get(key)

    def set(self, key: str, value: str) -> None:
        if self.fail:
            raise redis.RedisError("down")
        self.store[key] = value


class TestConfigBlobCache:
    @pytest.fixture
    def strict_run(self, db: Session, user_api_key: TestAuthContext) -> AssessmentRun:
        job_id = _seed_job(db, user_api_key, AssessmentStatus.PENDING)
        return _runs(db, job_id)["strict"]

    def _blob(self, db: Session, run: AssessmentRun, auth: TestAuthContext):
        from app.services.assessment.duplicate_detection import service

        return service._config_blob(session=db, run=run, project_id=auth.project_id)

    def test_a_cached_version_is_read_from_redis(
        self, db: Session, user_api_key, strict_run
    ) -> None:
        fake = _FakeRedis()

        with patch(f"{SERVICE}._redis", fake):
            first = self._blob(db, strict_run, user_api_key)
            with patch(
                f"{SERVICE}.api.get_config_blob",
                side_effect=AssertionError("the database must not be read"),
            ):
                second = self._blob(db, strict_run, user_api_key)

        assert second == first
        assert len(fake.store) == 1

    def test_a_stale_cached_value_is_replaced_from_the_database(
        self, db: Session, user_api_key, strict_run
    ) -> None:
        fake = _FakeRedis()

        with patch(f"{SERVICE}._redis", fake):
            expected = self._blob(db, strict_run, user_api_key)
            [key] = fake.store
            fake.store[key] = '{"stale": true}'

            blob = self._blob(db, strict_run, user_api_key)

        assert blob == expected
        assert AssessmentConfigBlob.model_validate_json(fake.store[key]) == expected

    def test_a_redis_failure_falls_back_to_the_database(
        self, db: Session, user_api_key, strict_run
    ) -> None:
        with patch(f"{SERVICE}._redis", _FakeRedis(fail=True)):
            blob = self._blob(db, strict_run, user_api_key)

        assert blob == api.get_config_blob(
            session=db, execution=strict_run, project_id=user_api_key.project_id
        )


@pytest.fixture
def receiver():
    """Local keep-alive HTTP server: /client-a sets a cookie; every request's Cookie header and client port is recorded."""
    seen: list[dict] = []

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            seen.append(
                {
                    "path": self.path,
                    "cookie": self.headers.get("Cookie"),
                    "port": self.client_address[1],
                }
            )
            self.send_response(200)
            if self.path == "/client-a":
                self.send_header("Set-Cookie", "secret=client-a; Path=/")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *_args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield SimpleNamespace(url=f"http://127.0.0.1:{server.server_port}", seen=seen)
    finally:
        server.shutdown()
        server.server_close()


class TestCallbackSession:
    # _post_callback is called directly: validate_callback_url rejects a local receiver.
    def test_a_cookie_from_one_receiver_never_reaches_another(self, receiver) -> None:
        session = create_callback_session(settings.DEDUP_CALLBACK_POOL_SIZE)
        _post_callback(f"{receiver.url}/client-a", b"{}", None, session)
        _post_callback(f"{receiver.url}/client-b", b"{}", None, session)

        assert receiver.seen[1]["cookie"] is None
        assert len(session.cookies) == 0

    def test_a_plain_session_would_leak_the_cookie(self, receiver) -> None:
        # Proves the receiver can catch a leak, so the test above is meaningful.
        session = requests.Session()
        _post_callback(f"{receiver.url}/client-a", b"{}", None, session)
        _post_callback(f"{receiver.url}/client-b", b"{}", None, session)

        assert receiver.seen[1]["cookie"] == "secret=client-a"

    def test_jobs_reuse_one_connection(self, receiver) -> None:
        session = create_callback_session(settings.DEDUP_CALLBACK_POOL_SIZE)
        for _ in range(3):
            _post_callback(f"{receiver.url}/client-a", b"{}", None, session)

        assert len({request["port"] for request in receiver.seen}) == 1

    def test_worker_session_ignores_environment_proxies_and_sizes_the_pool(
        self,
    ) -> None:
        from app.services.assessment.duplicate_detection import service

        session = service._callbacks

        assert session.trust_env is False
        adapter = session.get_adapter("https://hook.example.com")
        assert adapter._pool_maxsize == settings.DEDUP_CALLBACK_POOL_SIZE
