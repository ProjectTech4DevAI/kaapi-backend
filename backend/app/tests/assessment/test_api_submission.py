"""Tests for the BATCH API-client submit entrypoint (app/services/assessment/api/submission.py)."""

from contextlib import contextmanager
from unittest.mock import patch
from uuid import uuid4

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlmodel import select

from app.core.config import settings
from app.core.util import now
from app.crud.assessment import api
from app.crud.assessment.submission import create_submission
from app.crud.config.version import ConfigVersionCrud
from app.models.assessment import (
    Assessment,
    AssessmentCreate,
    AssessmentMethod,
    AssessmentStatus,
)
from app.models.config.assessment_blob import AssessmentConfigBlob
from app.models.config.config import ConfigTag
from app.services.assessment.api import submission
from app.tests.utils.auth import get_user_test_auth_context
from app.tests.utils.test_data import create_test_config, OPENAI_DEFAULT_MODEL
from app.tests.utils.utils import random_lower_string

_OPEN_ROWS = "app.services.assessment.api.submission.open_uploaded_rows"


def _serving(rows):
    """Stand-in for open_uploaded_rows that streams the given rows."""

    @contextmanager
    def _open(**_):
        yield iter(rows)

    return _open


def _assessment_config(
    db,
    project_id,
    *,
    provider="openai",
    model=OPENAI_DEFAULT_MODEL,
    input_schema=None,
    pre_filter_only=False,
):
    """ASSESSMENT config with the mandatory typed ``input_schema`` (default one text
    column ``a``); callers pass ``input_schema`` to exercise row-validation branches."""
    params = {
        "model": model,
        "json_output_schema": {
            "type": "object",
            "properties": {"s": {"type": "integer"}},
        },
        "submission": "Assess this submission.",
    }
    raw = {
        "input_schema": input_schema or {"a": {"type": "text"}},
        "assessment": {"provider": provider, "type": "text", "params": params},
    }
    if pre_filter_only:
        raw.pop("assessment")
        raw["pre_filters"] = {
            "topic_relevance": {
                "provider": provider,
                "params": {"model": model, "instructions": "On topic?"},
            }
        }
    blob = AssessmentConfigBlob.model_validate(raw)
    return create_test_config(
        db,
        project_id=project_id,
        name=f"assess-{random_lower_string()}",
        config_blob=blob,
        tag=ConfigTag.ASSESSMENT,
    )


def _request(config, data):
    return AssessmentCreate.model_validate(
        {
            "config": {"id": str(config.id), "version": 1},
            "input": {"data": data},
            "callback_url": "https://hook.example/cb",
            "request_metadata": {"ref": "abc"},
        }
    )


class TestSubmit:
    @pytest.fixture(autouse=True)
    def _bypass_callback_check(self):
        # These cases exercise config resolution, row validation and dispatch — not the
        # SSRF callback guard. Bypass its DNS-backed check so they don't depend on live
        # name resolution; the guard itself is covered by TestCallbackUrlValidation.
        with patch("app.services.assessment.api.submission.validate_callback_url"):
            yield

    @pytest.fixture(autouse=True)
    def _stub_submission_upload(self):
        # Submit stores the rows in object storage; these cases are not about that.
        with patch(
            "app.services.assessment.api.submission.upload_submission_rows",
            return_value="s3://bucket/submission.jsonl",
        ):
            yield

    def test_creates_assessment_run_and_dispatches(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _assessment_config(db, auth.project_id)
        request = _request(config, [{"a": "one"}, {"a": "two"}])

        with patch("app.celery.tasks.job_execution.run_assessment_api_batch") as task:
            response = submission.submit(
                session=db,
                request=request,
                organization_id=auth.organization_id,
                project_id=auth.project_id,
            )

        assert response.status == AssessmentStatus.PROCESSING
        assert response.message == "Your assessment is being processed"
        task.delay.assert_called_once()

        # Parent + execution persisted with the seeded runtime bag and PROCESSING status.
        assessment = db.get(Assessment, response.assessment_id)
        assert assessment.status == AssessmentStatus.PROCESSING
        executions = api.list_executions(
            session=db, assessment_id=response.assessment_id
        )
        assert len(executions) == 1
        execution = executions[0]
        assert execution.total_items == 2
        bag = execution.execution
        assert bag["provider"] == "openai"
        assert bag["gate_passed"] == [True, True]
        assert bag["stage"] == "assessment"
        assert bag["stage_status"] == AssessmentStatus.PENDING.value
        assert bag["callback_url"].startswith("https://hook.example")

    def test_response_creates_run_with_the_row_and_dispatches(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _assessment_config(db, auth.project_id)
        request = _request(config, {"a": "one"})

        with patch("app.celery.tasks.job_execution.run_assessment_response") as task:
            response = submission.submit(
                session=db,
                request=request,
                organization_id=auth.organization_id,
                project_id=auth.project_id,
            )

        assert response.status == AssessmentStatus.PROCESSING
        task.apply_async.assert_called_once()
        assessment = db.get(Assessment, response.assessment_id)
        assert assessment.method == AssessmentMethod.RESPONSE
        assert assessment.input == {"data": {"a": "one"}}
        assert assessment.submission_input is None
        (execution,) = api.list_executions(
            session=db, assessment_id=response.assessment_id
        )
        assert execution.total_items == 1
        assert execution.execution["gate_passed"] == [True]
        dispatch = task.apply_async.call_args.kwargs
        assert dispatch["kwargs"]["execution_id"] == execution.id
        errback = dispatch["link_error"]
        assert errback.task.endswith("fail_assessment_response")
        assert errback.kwargs == dispatch["kwargs"]

    def test_response_without_callback_url_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="needs a callback_url"):
            AssessmentCreate.model_validate(
                {
                    "config": {"id": str(uuid4()), "version": 1},
                    "input": {"data": {"a": "one"}},
                }
            )

    def test_pre_filter_only_config_runs_just_the_pre_filter(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _assessment_config(db, auth.project_id, pre_filter_only=True)
        request = _request(config, [{"a": "one"}])

        with patch("app.celery.tasks.job_execution.run_assessment_api_batch") as task:
            response = submission.submit(
                session=db,
                request=request,
                organization_id=auth.organization_id,
                project_id=auth.project_id,
            )

        task.delay.assert_called_once()
        (execution,) = api.list_executions(
            session=db, assessment_id=response.assessment_id
        )
        bag = execution.execution
        assert [step["stage"] for step in bag["pipeline"]] == ["topic_relevance"]
        assert bag["stage"] == "topic_relevance"
        assert bag["model"] == OPENAI_DEFAULT_MODEL

    def test_immediate_dispatch_keeps_trace_propagation(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _assessment_config(db, auth.project_id)
        request = _request(config, [{"a": "one"}])

        with patch("app.celery.tasks.job_execution.run_assessment_api_batch") as task:
            submission.submit(
                session=db,
                request=request,
                organization_id=auth.organization_id,
                project_id=auth.project_id,
            )

        task.delay.assert_called_once()
        assert "headers" not in task.delay.call_args.kwargs

    def test_row_missing_strict_column_is_422(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _assessment_config(
            db,
            auth.project_id,
            input_schema={"a": {"type": "text"}, "b": {"type": "text", "strict": True}},
        )
        request = _request(config, [{"a": "present"}, {"a": "present", "b": "here"}])

        with pytest.raises(HTTPException) as exc:
            submission.submit(
                session=db,
                request=request,
                organization_id=auth.organization_id,
                project_id=auth.project_id,
            )
        assert exc.value.status_code == 422
        assert "input.data[0]" in exc.value.detail
        assert "missing required column" in exc.value.detail

    def test_row_undeclared_column_is_422(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _assessment_config(
            db, auth.project_id, input_schema={"a": {"type": "text"}}
        )
        request = _request(config, [{"a": "one"}, {"a": "two", "extra": "nope"}])

        with pytest.raises(HTTPException) as exc:
            submission.submit(
                session=db,
                request=request,
                organization_id=auth.organization_id,
                project_id=auth.project_id,
            )
        assert exc.value.status_code == 422
        assert "input.data[1]" in exc.value.detail
        assert "not declared in input_schema" in exc.value.detail

    def test_row_attachment_value_not_url_is_422(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _assessment_config(
            db,
            auth.project_id,
            input_schema={"img": {"type": "image", "format": "url"}},
        )
        request = _request(config, [{"img": "not-a-url"}])

        with pytest.raises(HTTPException) as exc:
            submission.submit(
                session=db,
                request=request,
                organization_id=auth.organization_id,
                project_id=auth.project_id,
            )
        assert exc.value.status_code == 422
        assert "input.data[0]" in exc.value.detail
        assert "must be a URL" in exc.value.detail

    def test_gs_uri_attachment_value_passes_validation(self) -> None:
        # gs:// is allowed at submit-time; it is resolved before batch build.
        submission._validate_rows_against_schema(
            [{"img": "gs://bucket/key.png"}],
            {"img": {"type": "image", "format": "url"}},
        )

    def test_audio_column_with_audio_url_passes_validation(self) -> None:
        submission._validate_rows_against_schema(
            [{"clip": "https://x.com/a.wav?sig=1"}],
            {"clip": {"type": "audio", "format": "url"}},
        )

    def test_audio_column_with_video_url_is_422(self) -> None:
        with pytest.raises(HTTPException) as exc:
            submission._validate_rows_against_schema(
                [{"clip": "https://x.com/a.mp4"}],
                {"clip": {"type": "audio", "format": "url"}},
            )
        assert exc.value.status_code == 422
        assert "Change the column type to 'video'" in exc.value.detail

    @pytest.mark.parametrize(
        "cell",
        [
            "https://x.com/a.mp4,https://x.com/b.wav",
            "https://x.com/a.wav,https://x.com/b.mp4",
            "https://x.com/a.mp4\nhttps://x.com/b.wav",
        ],
    )
    def test_multi_url_cell_with_mistyped_url_is_422(self, cell: str) -> None:
        with pytest.raises(HTTPException) as exc:
            submission._validate_rows_against_schema(
                [{"clip": cell}], {"clip": {"type": "audio", "format": "url"}}
            )
        assert exc.value.status_code == 422
        assert "points to a 'video'" in exc.value.detail

    def test_multi_url_cell_with_non_url_part_is_422(self) -> None:
        with pytest.raises(HTTPException) as exc:
            submission._validate_rows_against_schema(
                [{"clip": "https://x.com/a.wav, not-a-url"}],
                {"clip": {"type": "audio", "format": "url"}},
            )
        assert "must be a URL" in exc.value.detail

    def test_multi_url_cell_with_all_audio_urls_passes(self) -> None:
        submission._validate_rows_against_schema(
            [{"clip": "https://x.com/a.wav, gs://b/c.mp3\nhttps://x.com/d.m4a?sig=1"}],
            {"clip": {"type": "audio", "format": "url"}},
        )

    def test_unsupported_provider_is_422(self, db) -> None:
        auth = get_user_test_auth_context(db)
        # Build a config whose stored blob names an unsupported batch provider.
        config = _assessment_config(db, auth.project_id, provider="openai")
        request = _request(config, [{"a": "one"}])
        with patch(
            "app.services.assessment.api.submission.batch_service.is_supported_provider",
            return_value=False,
        ):
            with pytest.raises(HTTPException) as exc:
                submission.submit(
                    session=db,
                    request=request,
                    organization_id=auth.organization_id,
                    project_id=auth.project_id,
                )
        assert exc.value.status_code == 422
        assert "not supported" in exc.value.detail

    def test_config_not_found_is_404(self, db) -> None:
        auth = get_user_test_auth_context(db)
        request = AssessmentCreate.model_validate(
            {
                "config": {"id": str(uuid4()), "version": 1},
                "input": {"data": [{"a": "1"}]},
                "callback_url": "https://hook.example/cb",
            }
        )
        with pytest.raises(HTTPException) as exc:
            submission.submit(
                session=db,
                request=request,
                organization_id=auth.organization_id,
                project_id=auth.project_id,
            )
        assert exc.value.status_code == 404

    def test_deleted_version_left_in_cache_is_404(self, db, isolated_cache) -> None:
        auth = get_user_test_auth_context(db)
        config = _assessment_config(db, auth.project_id)
        request = _request(config, [{"a": "one"}])
        api.read_assessment_blob(
            session=db, project_id=auth.project_id, config_id=config.id, version=1
        )
        # Soft-delete without eviction, as when the Redis delete fails.
        version = ConfigVersionCrud(
            session=db, config_id=config.id, project_id=auth.project_id
        ).exists_or_raise(1)
        version.deleted_at = now()
        db.add(version)
        db.commit()
        assert isolated_cache.store

        with pytest.raises(HTTPException) as exc:
            submission.submit(
                session=db,
                request=request,
                organization_id=auth.organization_id,
                project_id=auth.project_id,
            )
        assert exc.value.status_code == 404

    def test_base64_attachment_column_is_422(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _assessment_config(
            db,
            auth.project_id,
            input_schema={"img": {"type": "image", "format": "base64"}},
        )
        # URL value clears row-validation so build_rows is what rejects base64-format.
        request = _request(config, [{"img": "https://x/a.png"}])
        with pytest.raises(HTTPException) as exc:
            submission.submit(
                session=db,
                request=request,
                organization_id=auth.organization_id,
                project_id=auth.project_id,
            )
        assert exc.value.status_code == 422
        assert "url-format" in exc.value.detail

    def test_dispatch_failure_marks_failed_and_503(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _assessment_config(db, auth.project_id)
        request = _request(config, [{"a": "one"}])

        with patch("app.celery.tasks.job_execution.run_assessment_api_batch") as task:
            task.delay.side_effect = RuntimeError("broker down")
            with pytest.raises(HTTPException) as exc:
                submission.submit(
                    session=db,
                    request=request,
                    organization_id=auth.organization_id,
                    project_id=auth.project_id,
                )
        assert exc.value.status_code == 503

        # The just-created assessment was flipped to FAILED before the 503 surfaced.
        latest = db.exec(
            select(Assessment)
            .where(Assessment.project_id == auth.project_id)
            .order_by(Assessment.inserted_at.desc())
        ).first()
        assert latest.status == AssessmentStatus.FAILED


class TestSubmissionDocId:
    """The `submission_doc_id` branch: rows come from a stored submission file."""

    @pytest.fixture(autouse=True)
    def _bypass_callback_check(self):
        with (
            patch("app.services.assessment.api.submission.validate_callback_url"),
            patch(
                "app.services.assessment.api.submission.upload_submission_rows",
                return_value="s3://bucket/submission.jsonl",
            ),
        ):
            yield

    def _request(self, config, submission_doc_id):
        return AssessmentCreate.model_validate(
            {
                "config": {"id": str(config.id), "version": 1},
                "input": {"submission_doc_id": str(submission_doc_id)},
                "callback_url": "https://hook.example/cb",
            }
        )

    def _submit(self, db, auth, config, submission_doc_id):
        return submission.submit(
            session=db,
            request=self._request(config, submission_doc_id),
            organization_id=auth.organization_id,
            project_id=auth.project_id,
        )

    def test_rows_are_read_from_the_submission(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _assessment_config(db, auth.project_id)
        stored = create_submission(
            session=db,
            name="rows",
            object_store_url="s3://bucket/rows.csv",
            total_items=2,
            organization_id=auth.organization_id,
            project_id=auth.project_id,
        )

        with (
            patch(_OPEN_ROWS, _serving([{"a": "one"}, {"a": "two"}])),
            patch("app.celery.tasks.job_execution.run_assessment_api_batch"),
        ):
            response = self._submit(db, auth, config, stored.id)

        assert response.status == AssessmentStatus.PROCESSING

    def test_unknown_submission_is_404(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _assessment_config(db, auth.project_id)
        with pytest.raises(HTTPException) as exc:
            self._submit(db, auth, config, uuid4())
        assert exc.value.status_code == 404

    def test_unreadable_submission_is_502(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _assessment_config(db, auth.project_id)
        stored = create_submission(
            session=db,
            name="unreadable",
            object_store_url="s3://bucket/rows.csv",
            total_items=1,
            organization_id=auth.organization_id,
            project_id=auth.project_id,
        )

        with patch(_OPEN_ROWS, side_effect=RuntimeError("s3 down")):
            with pytest.raises(HTTPException) as exc:
                self._submit(db, auth, config, stored.id)
        assert exc.value.status_code == 502

    def test_empty_submission_is_422(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _assessment_config(db, auth.project_id)
        stored = create_submission(
            session=db,
            name="empty",
            object_store_url="s3://bucket/rows.csv",
            total_items=0,
            organization_id=auth.organization_id,
            project_id=auth.project_id,
        )

        with patch(_OPEN_ROWS, _serving([])):
            with pytest.raises(HTTPException) as exc:
                self._submit(db, auth, config, stored.id)
        assert exc.value.status_code == 422


class TestCallbackUrlValidation:
    """BUG 3 regression: submission.submit validates callback_url up front (HTTPS +
    SSRF/private-IP guard) and maps failure to 422, instead of only at delivery time."""

    def _submit(self, db, auth, config, callback_url):
        request = AssessmentCreate.model_validate(
            {
                "config": {"id": str(config.id), "version": 1},
                "input": {"data": [{"a": "one"}]},
                "callback_url": callback_url,
            }
        )
        return submission.submit(
            session=db,
            request=request,
            organization_id=auth.organization_id,
            project_id=auth.project_id,
        )

    def test_non_https_callback_is_422(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _assessment_config(db, auth.project_id)
        with pytest.raises(HTTPException) as exc:
            self._submit(db, auth, config, "http://example.com/hook")
        assert exc.value.status_code == 422
        assert "HTTPS" in exc.value.detail

    def test_private_ip_callback_is_422(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _assessment_config(db, auth.project_id)
        with pytest.raises(HTTPException) as exc:
            self._submit(db, auth, config, "https://10.0.0.1/hook")
        assert exc.value.status_code == 422

    def test_loopback_callback_is_422(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _assessment_config(db, auth.project_id)
        with pytest.raises(HTTPException) as exc:
            self._submit(db, auth, config, "https://127.0.0.1/hook")
        assert exc.value.status_code == 422

    def test_valid_public_https_callback_succeeds(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _assessment_config(db, auth.project_id)
        # Assert the guard is invoked with the exact URL rather than trusting live DNS.
        with (
            patch(
                "app.services.assessment.api.submission.validate_callback_url"
            ) as validate,
            patch("app.celery.tasks.job_execution.run_assessment_api_batch") as task,
            patch(
                "app.services.assessment.api.submission.upload_submission_rows",
                return_value="s3://bucket/submission.jsonl",
            ),
        ):
            response = self._submit(db, auth, config, "https://example.com/hook")
        validate.assert_called_once_with("https://example.com/hook")
        assert response.status == AssessmentStatus.PROCESSING
        task.delay.assert_called_once()


class TestCreateAssessmentRoute:
    @pytest.fixture(autouse=True)
    def _bypass_callback_check(self):
        with (
            patch("app.services.assessment.api.submission.validate_callback_url"),
            patch(
                "app.services.assessment.api.submission.upload_submission_rows",
                return_value="s3://bucket/submission.jsonl",
            ),
        ):
            yield

    def test_batch_input_dispatches_and_returns_202_body(
        self, client: TestClient, superuser_api_key_header, superuser_api_key, db
    ) -> None:
        config = _assessment_config(db, superuser_api_key.project_id)
        body = {
            "config": {"id": str(config.id), "version": 1},
            "input": {"data": [{"a": "one"}]},
            "callback_url": "https://hook.example/cb",
        }
        with patch("app.celery.tasks.job_execution.run_assessment_api_batch") as task:
            resp = client.post(
                f"{settings.API_V1_STR}/assessments",
                headers=superuser_api_key_header,
                json=body,
            )
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data["status"] == "PROCESSING"
        assert data["message"] == "Your assessment is being processed"
        task.delay.assert_called_once()
