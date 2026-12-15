"""Tests for the API-client read endpoints: the assessment list and the poll detail."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy.exc import InvalidRequestError

from app.core.cloud.storage import CloudStorageError, ObjectNotFoundError
from app.crud.assessment import api
from app.models.assessment import (
    AssessmentMethod,
    AssessmentStatus,
    AssessmentSubmission,
    BatchRunState,
)
from app.models.config.assessment_blob import AssessmentConfigBlob
from app.models.config.config import ConfigTag
from app.services.assessment.api.results import (
    build_detail,
    build_result,
    build_summary,
)
from app.tests.utils.auth import get_user_test_auth_context
from app.tests.utils.test_data import create_test_config, OPENAI_DEFAULT_MODEL
from app.tests.utils.utils import random_lower_string

_PRESIGN_STORE = "app.services.assessment.api.result_files.get_cloud_storage"
_HEAD_STORE = "app.services.assessment.api.results.get_cloud_storage"


def _signing_storage() -> MagicMock:
    """Storage stand-in that signs every url as ``signed:<url>``."""
    storage = MagicMock()
    storage.get_signed_url.side_effect = lambda url, expires_in: f"signed:{url}"
    return storage


def _config(db, project_id):
    blob = AssessmentConfigBlob.model_validate(
        {
            "input_schema": {"a": {"type": "text"}},
            "assessment": {
                "provider": "openai",
                "type": "text",
                "params": {"model": OPENAI_DEFAULT_MODEL, "submission": "Assess {a}"},
            },
        }
    )
    return create_test_config(
        db,
        project_id=project_id,
        name=f"assess-{random_lower_string()}",
        config_blob=blob,
        tag=ConfigTag.ASSESSMENT,
    )


def _bag(total: int, **overrides) -> BatchRunState:
    bag: BatchRunState = {
        "pipeline": [{"stage": "assessment", "kind": "ASSESSMENT"}],
        "stage": "assessment",
        "stage_status": "PROCESSING",
        "stage_batches": {},
        "stage_output_urls": {},
        "verdicts": {},
        "counters": {},
        "gate_passed": [True] * total,
        "provider": "openai",
        "model": OPENAI_DEFAULT_MODEL,
        "input_schema": {"a": {"type": "text"}},
        "callback_url": None,
        "request_metadata": None,
    }
    bag.update(overrides)  # type: ignore[typeddict-item]
    return bag


def _seed(
    db,
    auth,
    *,
    total=2,
    config=None,
    name="run",
    bag=None,
    submission_input=None,
    submission_id=None,
):
    assessment = api.create_assessment(
        session=db,
        method=AssessmentMethod.BATCH,
        input=None,
        experiment_name=name,
        submission_input=submission_input,
        submission_id=submission_id,
        organization_id=auth.organization_id,
        project_id=auth.project_id,
    )
    execution = api.create_execution(
        session=db,
        assessment_id=assessment.id,
        config_id=(config or _config(db, auth.project_id)).id,
        config_version=1,
        total_items=total,
    )
    api.save_execution_state(session=db, execution=execution, state=bag or _bag(total))
    return assessment, execution


def _list(db, auth, **kwargs):
    return api.list_assessments_with_execution(
        session=db,
        organization_id=auth.organization_id,
        project_id=auth.project_id,
        limit=kwargs.pop("limit", 50),
        **kwargs,
    )


def _route_context(auth):
    return SimpleNamespace(
        organization_=SimpleNamespace(id=auth.organization_id),
        project_=SimpleNamespace(id=auth.project_id),
    )


class TestListFilters:
    def test_lists_newest_first(self, db) -> None:
        auth = get_user_test_auth_context(db)
        _seed(db, auth, name="older")
        _seed(db, auth, name="newer")

        names = [a.experiment_name for a, _, _, _ in _list(db, auth)]
        assert names.index("newer") < names.index("older")

    def test_config_and_version_narrow_the_list(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _config(db, auth.project_id)
        other = _config(db, auth.project_id)
        _seed(db, auth, config=config, name="wanted")
        _seed(db, auth, config=other, name="other-config")

        rows = _list(db, auth, config_id=config.id, config_version=1)
        assert [a.experiment_name for a, _, _, _ in rows] == ["wanted"]
        assert _list(db, auth, config_id=config.id, config_version=2) == []

    def test_scoped_to_the_project(self, db) -> None:
        auth = get_user_test_auth_context(db)
        _seed(db, auth)

        rows = api.list_assessments_with_execution(
            session=db,
            organization_id=auth.organization_id,
            project_id=auth.project_id + 1,
            limit=10,
        )
        assert rows == []

    def test_limit_and_offset_page_through(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _config(db, auth.project_id)
        for i in range(3):
            _seed(db, auth, config=config, name=f"run-{i}")

        first = _list(db, auth, config_id=config.id, limit=2)
        second = _list(db, auth, config_id=config.id, limit=2, offset=2)
        assert [a.experiment_name for a, _, _, _ in first] == ["run-2", "run-1"]
        assert [a.experiment_name for a, _, _, _ in second] == ["run-0"]

    def test_stage_progress_comes_from_sql(self, db) -> None:
        auth = get_user_test_auth_context(db)
        bag = _bag(
            1,
            pipeline=[
                {"stage": "topic_relevance", "kind": "GATE"},
                {"stage": "assessment", "kind": "ASSESSMENT"},
            ],
            stage="topic_relevance",
            stage_status="COMPLETED",
        )
        assessment, _ = _seed(db, auth, total=1, bag=bag)

        [(_, _, _, progress)] = _list(db, auth, assessment_id=assessment.id)
        assert progress == {
            "stage": "topic_relevance",
            "stage_status": "COMPLETED",
            "stages": ["topic_relevance", "assessment"],
        }

    def test_heavy_columns_are_never_loaded(self, db) -> None:
        auth = get_user_test_auth_context(db)
        assessment, _ = _seed(db, auth)
        assessment_id = assessment.id
        db.expunge_all()

        [(listed, execution, _, _)] = _list(db, auth, assessment_id=assessment_id)
        with pytest.raises(InvalidRequestError):
            _ = listed.input
        with pytest.raises(InvalidRequestError):
            _ = execution.execution

    def test_count_matches_the_filters(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _config(db, auth.project_id)
        _seed(db, auth, config=config)
        _seed(db, auth, config=config)

        count = api.count_assessments(
            session=db,
            organization_id=auth.organization_id,
            project_id=auth.project_id,
            config_id=config.id,
            config_version=1,
        )
        assert count == 2


class TestListRoute:
    def test_metadata_reports_paging(self, db) -> None:
        from app.api.routes.assessment.api import list_assessments

        auth = get_user_test_auth_context(db)
        config = _config(db, auth.project_id)
        for _ in range(3):
            _seed(db, auth, config=config)

        response = list_assessments(
            session=db,
            auth_context=_route_context(auth),
            config_id=config.id,
            version=None,
            limit=2,
            offset=0,
        )
        assert len(response.data) == 2
        assert response.metadata == {
            "total": 3,
            "limit": 2,
            "offset": 0,
            "has_more": True,
        }

        last = list_assessments(
            session=db,
            auth_context=_route_context(auth),
            config_id=config.id,
            version=None,
            limit=2,
            offset=2,
        )
        assert last.metadata["has_more"] is False


class TestSummary:
    def test_reads_stage_off_the_row_without_touching_storage(self, db) -> None:
        auth = get_user_test_auth_context(db)
        assessment, _ = _seed(db, auth, total=3)

        with patch(_PRESIGN_STORE) as storage:
            summary = build_summary(_list(db, auth, assessment_id=assessment.id)[0])

        storage.assert_not_called()
        assert summary.total_items == 3
        assert summary.stage == "assessment"
        assert summary.stage_status == "PROCESSING"
        assert summary.stages == ["assessment"]
        assert summary.config is not None

    def test_survives_a_missing_execution(self, db) -> None:
        auth = get_user_test_auth_context(db)
        assessment = api.create_assessment(
            session=db,
            method=AssessmentMethod.BATCH,
            input=None,
            organization_id=auth.organization_id,
            project_id=auth.project_id,
        )

        [row] = _list(db, auth, assessment_id=assessment.id)
        summary = build_summary(row)
        assert summary.total_items == 0
        assert summary.config is None
        assert summary.stages == []
        assert summary.stage is None


class TestDetail:
    def test_returns_signed_files_and_no_rows(self, db) -> None:
        auth = get_user_test_auth_context(db)
        assessment, _ = _seed(db, auth, submission_input="s3://b/sub.jsonl")
        api.set_result_files(
            session=db,
            assessment=assessment,
            files={
                "assessment": {"object_store_url": "s3://b/assessment.jsonl"},
                "errors": {"object_store_url": "s3://b/errors.jsonl"},
            },
        )

        with patch(_PRESIGN_STORE, return_value=_signing_storage()):
            detail = build_detail(session=db, assessment=assessment)

        assert detail.status == AssessmentStatus.PENDING
        assert detail.total_items == 2
        assert detail.files.assessment == "signed:s3://b/assessment.jsonl"
        assert detail.files.errors == "signed:s3://b/errors.jsonl"
        assert detail.files.input == "signed:s3://b/sub.jsonl"
        assert detail.files.topic_relevance is None
        assert "items" not in detail.model_dump()

    def test_old_runs_fall_back_to_the_bag_urls(self, db) -> None:
        auth = get_user_test_auth_context(db)
        bag = _bag(
            1,
            stage_output_urls={
                "topic_relevance": "s3://b/tr.jsonl",
                "assessment": None,
            },
        )
        assessment, _ = _seed(db, auth, total=1, bag=bag)
        api.set_result_files(
            session=db,
            assessment=assessment,
            files={"assessment": {"object_store_url": "s3://b/recorded.jsonl"}},
        )

        with patch(_PRESIGN_STORE, return_value=_signing_storage()):
            detail = build_detail(session=db, assessment=assessment)

        assert detail.files.topic_relevance == "signed:s3://b/tr.jsonl"
        assert detail.files.assessment == "signed:s3://b/recorded.jsonl"
        assert detail.files.input is None

    def _uploaded(self, db, auth) -> AssessmentSubmission:
        submission = AssessmentSubmission(
            name=f"upload-{random_lower_string()}",
            object_store_url="s3://b/submissions/x/upload.csv",
            total_items=1,
            organization_id=auth.organization_id,
            project_id=auth.project_id,
        )
        db.add(submission)
        db.commit()
        db.refresh(submission)
        return submission

    def test_uploaded_submission_signs_its_parsed_rows(self, db) -> None:
        auth = get_user_test_auth_context(db)
        submission = self._uploaded(db, auth)
        assessment, _ = _seed(db, auth, total=1, submission_id=submission.id)

        with (
            patch(_HEAD_STORE) as head_store,
            patch(_PRESIGN_STORE, return_value=_signing_storage()),
        ):
            detail = build_detail(session=db, assessment=assessment)

        head_store.return_value.head.assert_called_once_with(
            "s3://b/submissions/x/submission.jsonl"
        )
        assert detail.files.input == "signed:s3://b/submissions/x/submission.jsonl"

    def test_old_upload_without_parsed_rows_signs_the_original(self, db) -> None:
        auth = get_user_test_auth_context(db)
        submission = self._uploaded(db, auth)
        assessment, _ = _seed(db, auth, total=1, submission_id=submission.id)

        with (
            patch(_HEAD_STORE) as head_store,
            patch(_PRESIGN_STORE, return_value=_signing_storage()),
        ):
            head_store.return_value.head.side_effect = ObjectNotFoundError("gone")
            detail = build_detail(session=db, assessment=assessment)

        assert detail.files.input == "signed:s3://b/submissions/x/upload.csv"

    def test_failed_head_check_still_signs_parsed_rows(self, db) -> None:
        auth = get_user_test_auth_context(db)
        submission = self._uploaded(db, auth)
        assessment, _ = _seed(db, auth, total=1, submission_id=submission.id)

        with (
            patch(_HEAD_STORE) as head_store,
            patch(_PRESIGN_STORE, return_value=_signing_storage()),
        ):
            head_store.return_value.head.side_effect = CloudStorageError("denied")
            detail = build_detail(session=db, assessment=assessment)

        assert detail.files.input == "signed:s3://b/submissions/x/submission.jsonl"

    def test_unavailable_head_storage_still_signs_parsed_rows(self, db) -> None:
        auth = get_user_test_auth_context(db)
        submission = self._uploaded(db, auth)
        assessment, _ = _seed(db, auth, total=1, submission_id=submission.id)

        with (
            patch(_HEAD_STORE, side_effect=ValueError("no storage")),
            patch(_PRESIGN_STORE, return_value=_signing_storage()),
        ):
            detail = build_detail(session=db, assessment=assessment)

        assert detail.files.input == "signed:s3://b/submissions/x/submission.jsonl"

    def test_a_failing_presign_drops_only_its_own_file(self, db) -> None:
        auth = get_user_test_auth_context(db)
        assessment, _ = _seed(db, auth, submission_input="s3://b/sub.jsonl")
        api.set_result_files(
            session=db,
            assessment=assessment,
            files={"assessment": {"object_store_url": "s3://b/assessment.jsonl"}},
        )
        storage = _signing_storage()

        def _sign(url, expires_in):
            if url.endswith("assessment.jsonl"):
                raise CloudStorageError("denied")
            return f"signed:{url}"

        storage.get_signed_url.side_effect = _sign
        with patch(_PRESIGN_STORE, return_value=storage):
            detail = build_detail(session=db, assessment=assessment)

        assert detail.files.assessment is None
        assert detail.files.input == "signed:s3://b/sub.jsonl"

    def test_unavailable_storage_returns_no_files(self, db) -> None:
        auth = get_user_test_auth_context(db)
        assessment, _ = _seed(db, auth, submission_input="s3://b/sub.jsonl")

        with patch(_PRESIGN_STORE, side_effect=ValueError("no storage")):
            detail = build_detail(session=db, assessment=assessment)

        assert detail.files.model_dump() == {
            "topic_relevance": None,
            "assessment": None,
            "errors": None,
            "input": None,
        }


class TestCallbackResult:
    """Parsed rows now reach clients only through the callback's ``build_result``."""

    def test_gated_rows_carry_their_verdict(self, db) -> None:
        auth = get_user_test_auth_context(db)
        bag = _bag(
            2,
            gate_passed=[False, True],
            verdicts={
                "topic_relevance": {
                    "0": {"verdict": False, "reasoning": "off topic"},
                    "1": {"verdict": True, "reasoning": "on topic"},
                }
            },
        )
        assessment, _ = _seed(db, auth, total=2, bag=bag)

        result = build_result(session=db, assessment=assessment)

        gated = result.items[0]
        assert gated.output.assessment is None
        assert gated.output.pre_filter is not None
        assert gated.output.pre_filter.topic_relevance.verdict is False
        assert result.counts.filtered == 1

    def test_pre_filter_only_run_reports_its_own_row_errors(self, db) -> None:
        auth = get_user_test_auth_context(db)
        bag = _bag(
            2,
            pipeline=[{"stage": "topic_relevance", "kind": "GATE"}],
            stage="topic_relevance",
            stage_status="COMPLETED",
            verdicts={
                "topic_relevance": {
                    "0": {"verdict": True, "reasoning": "on topic"},
                    "1": {"verdict": True, "reasoning": ""},
                }
            },
            stage_errors={"topic_relevance": {"1": "provider boom"}},
        )
        assessment, _ = _seed(db, auth, total=2, bag=bag)

        result = build_result(session=db, assessment=assessment)

        assert [item.output.assessment for item in result.items] == [None, None]
        assert result.items[0].error is None
        assert result.items[1].error == "provider boom"
        assert result.counts.errors == 1
        assert result.counts.assessed == 0


class TestDetailRouteGuards:
    def test_run_assessment_is_rejected(self, db) -> None:
        from app.api.routes.assessment.api import get_assessment_detail

        auth = get_user_test_auth_context(db)
        assessment = api.create_assessment(
            session=db,
            method=AssessmentMethod.RUN,
            input={"prompt": "p"},
            organization_id=auth.organization_id,
            project_id=auth.project_id,
        )

        with pytest.raises(HTTPException) as exc:
            get_assessment_detail(
                assessment_id=assessment.id,
                session=db,
                auth_context=_route_context(auth),
            )
        assert exc.value.status_code == 422

    def test_unknown_assessment_is_404(self, db) -> None:
        from app.api.routes.assessment.api import get_assessment_detail

        auth = get_user_test_auth_context(db)
        with pytest.raises(HTTPException) as exc:
            get_assessment_detail(
                assessment_id=uuid4(),
                session=db,
                auth_context=_route_context(auth),
            )
        assert exc.value.status_code == 404

    def test_detail_never_loads_legacy_input(self, db) -> None:
        auth = get_user_test_auth_context(db)
        assessment = api.create_assessment(
            session=db,
            method=AssessmentMethod.BATCH,
            input={"data": [{"a": "x" * 1000}]},
            organization_id=auth.organization_id,
            project_id=auth.project_id,
        )
        assessment_id = assessment.id
        db.expunge_all()

        loaded = api.get_batch_detail_assessment(
            session=db,
            assessment_id=assessment_id,
            organization_id=auth.organization_id,
            project_id=auth.project_id,
        )
        with pytest.raises(InvalidRequestError):
            _ = loaded.input

    def test_route_returns_files(self, db) -> None:
        from app.api.routes.assessment.api import get_assessment_detail

        auth = get_user_test_auth_context(db)
        assessment, _ = _seed(db, auth, submission_input="s3://b/sub.jsonl")

        with patch(_PRESIGN_STORE, return_value=_signing_storage()):
            response = get_assessment_detail(
                assessment_id=assessment.id,
                session=db,
                auth_context=_route_context(auth),
            )
        assert response.data.files.input == "signed:s3://b/sub.jsonl"
