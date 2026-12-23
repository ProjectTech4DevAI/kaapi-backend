"""Tests for the assessment API-client CRUD (app/crud/assessment/api.py) and the
API-client models (derive_method, assessment_blob validators). Real test session."""

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from app.crud.assessment import api
from app.crud.config import ConfigCrud, ConfigVersionCrud
from app.models.assessment import (
    Assessment,
    AssessmentMethod,
    AssessmentStatus,
    BatchInput,
    ResponseInput,
    derive_method,
)
from app.models.batch_job import BatchJob, BatchJobType
from app.models.config.assessment_blob import (
    DEFAULT_PREFILTER_MODEL,
    AssessmentConfigBlob,
    InputColumn,
    TopicRelevanceFilter,
)
from app.models.config.config import ConfigTag
from app.models.job import Job, JobType
from app.tests.utils.auth import get_user_test_auth_context
from app.tests.utils.test_data import (
    OPENAI_DEFAULT_MODEL,
    create_test_config,
    create_test_project,
)
from app.tests.utils.utils import random_lower_string


def _config(db, project_id):
    blob = AssessmentConfigBlob.model_validate(
        {
            "input_schema": {"a": {"type": "text"}},
            "assessment": {
                "provider": "openai",
                "type": "text",
                "params": {
                    "model": OPENAI_DEFAULT_MODEL,
                    "submission": "assess {a}",
                },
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


class TestApiCrudRoundTrip:
    def test_create_save_link_list_update(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _config(db, auth.project_id)

        assessment = api.create_assessment(
            session=db,
            method=AssessmentMethod.BATCH,
            input={"data": [{"a": "1"}]},
            organization_id=auth.organization_id,
            project_id=auth.project_id,
        )
        assert assessment.status == AssessmentStatus.PENDING

        execution = api.create_execution(
            session=db,
            assessment_id=assessment.id,
            config_id=config.id,
            config_version=1,
            total_items=1,
        )
        assert execution.status == AssessmentStatus.PENDING

        state = {
            "pipeline": [{"stage": "assessment", "kind": "ASSESSMENT"}],
            "stage": "assessment",
            "stage_status": "PENDING",
            "stage_batches": {},
            "stage_output_urls": {},
            "verdicts": {},
            "counters": {},
            "gate_passed": [True],
            "provider": "openai",
            "model": OPENAI_DEFAULT_MODEL,
            "input_schema": None,
            "callback_url": "https://hook/cb",
            "request_metadata": None,
        }
        api.save_execution_state(session=db, execution=execution, state=state)
        db.refresh(execution)
        assert execution.execution["provider"] == "openai"
        assert execution.execution["gate_passed"] == [True]

        job = BatchJob(
            provider="openai",
            job_type=BatchJobType.ASSESSMENT.value,
            organization_id=auth.organization_id,
            project_id=auth.project_id,
        )
        db.add(job)
        db.commit()
        db.refresh(job)
        api.set_execution_batch_job(
            session=db, execution=execution, batch_job_id=job.id
        )
        db.refresh(execution)
        assert execution.batch_job_id == job.id

        listed = api.list_executions(session=db, assessment_id=assessment.id)
        assert [e.id for e in listed] == [execution.id]

        api.update_status(session=db, obj=execution, status=AssessmentStatus.COMPLETED)
        api.update_status(session=db, obj=assessment, status=AssessmentStatus.COMPLETED)
        db.refresh(execution)
        db.refresh(assessment)
        assert execution.status == AssessmentStatus.COMPLETED
        assert assessment.status == AssessmentStatus.COMPLETED

    def test_set_assessment_job_links_job(self, db) -> None:
        auth = get_user_test_auth_context(db)
        assessment = api.create_assessment(
            session=db,
            method=AssessmentMethod.RESPONSE,
            input={"attachments": []},
            organization_id=auth.organization_id,
            project_id=auth.project_id,
        )
        job = Job(job_type=JobType.ASSESSMENT, project_id=auth.project_id)
        db.add(job)
        db.commit()
        db.refresh(job)
        api.set_assessment_job(session=db, assessment=assessment, job_id=job.id)
        db.refresh(assessment)
        assert assessment.job_id == job.id

    def test_list_executions_orders_by_id(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _config(db, auth.project_id)
        assessment = api.create_assessment(
            session=db,
            method=AssessmentMethod.BATCH,
            input={"data": [{"a": "1"}]},
            organization_id=auth.organization_id,
            project_id=auth.project_id,
        )
        first = api.create_execution(
            session=db,
            assessment_id=assessment.id,
            config_id=config.id,
            config_version=1,
            total_items=1,
        )
        second = api.create_execution(
            session=db,
            assessment_id=assessment.id,
            config_id=config.id,
            config_version=1,
            total_items=1,
        )
        listed = api.list_executions(session=db, assessment_id=assessment.id)
        assert [e.id for e in listed] == [first.id, second.id]


class TestSetResultFiles:
    def _assessment(self, db, auth):
        return api.create_assessment(
            session=db,
            method=AssessmentMethod.BATCH,
            input={"data": [{"a": "1"}]},
            organization_id=auth.organization_id,
            project_id=auth.project_id,
        )

    def test_second_kind_does_not_evict_the_first(self, db) -> None:
        auth = get_user_test_auth_context(db)
        assessment = self._assessment(db, auth)

        api.set_result_files(
            session=db,
            assessment=assessment,
            files={"results": {"url": "s3://b/out.jsonl", "count": 998}},
        )
        api.set_result_files(
            session=db,
            assessment=assessment,
            files={"errors": {"url": "s3://b/errors.jsonl", "count": 389}},
        )

        db.refresh(assessment)
        assert assessment.result_files == {
            "results": {"url": "s3://b/out.jsonl", "count": 998},
            "errors": {"url": "s3://b/errors.jsonl", "count": 389},
        }

    def test_rerecording_a_kind_replaces_only_that_kind(self, db) -> None:
        auth = get_user_test_auth_context(db)
        assessment = self._assessment(db, auth)

        api.set_result_files(
            session=db,
            assessment=assessment,
            files={
                "results": {"url": "s3://b/stale.jsonl", "count": 1},
                "errors": {"url": "s3://b/errors.jsonl", "count": 389},
            },
        )
        api.set_result_files(
            session=db,
            assessment=assessment,
            files={"results": {"url": "s3://b/fresh.jsonl", "count": 998}},
        )

        db.refresh(assessment)
        assert assessment.result_files["results"] == {
            "url": "s3://b/fresh.jsonl",
            "count": 998,
        }
        assert assessment.result_files["errors"]["count"] == 389


class TestDeriveMethod:
    def test_response_input(self) -> None:
        assert (
            derive_method(ResponseInput(data={"a": "1"})) == AssessmentMethod.RESPONSE
        )

    def test_batch_input(self) -> None:
        assert derive_method(BatchInput(data=[{"a": "1"}])) == AssessmentMethod.BATCH


class TestPreFilterValidators:
    def test_instructions_in_params_accepted(self) -> None:
        flt = TopicRelevanceFilter.model_validate(
            {
                "provider": "openai",
                "params": {
                    "model": OPENAI_DEFAULT_MODEL,
                    "instructions": "Is this on topic?",
                },
                "stop_on_fail": True,
            }
        )
        assert flt.params["instructions"] == "Is this on topic?"
        assert flt.stop_on_fail is True

    def test_missing_instructions_rejected(self) -> None:
        with pytest.raises(ValidationError):
            TopicRelevanceFilter.model_validate(
                {"provider": "openai", "params": {"model": OPENAI_DEFAULT_MODEL}}
            )

    def test_empty_instructions_rejected(self) -> None:
        with pytest.raises(ValidationError):
            TopicRelevanceFilter.model_validate(
                {
                    "provider": "openai",
                    "params": {"model": OPENAI_DEFAULT_MODEL, "instructions": ""},
                }
            )

    def test_default_model_gets_effort_summary_and_drops_temperature(self) -> None:
        flt = TopicRelevanceFilter.model_validate(
            {
                "provider": "openai",
                "params": {
                    "model": DEFAULT_PREFILTER_MODEL,
                    "instructions": "on topic?",
                    "temperature": 0.7,
                },
            }
        )
        assert flt.params["effort"] == "high"
        assert flt.params["summary"] == "auto"
        assert "temperature" not in flt.params


def _assessment_params(*, input_schema: dict | None = None, **extra) -> dict:
    params = {
        "model": OPENAI_DEFAULT_MODEL,
        "submission": "Assess this submission.",
    }
    params.update(extra)
    return {
        "input_schema": input_schema or {"a": {"type": "text"}},
        "assessment": {"provider": "openai", "type": "text", "params": params},
    }


class TestAssessmentCompletionConfigValidator:
    def test_temperature_dropped_when_not_user_set(self) -> None:
        blob = AssessmentConfigBlob.model_validate(_assessment_params())
        assert "temperature" not in blob.assessment.params

    def test_user_set_temperature_kept(self) -> None:
        blob = AssessmentConfigBlob.model_validate(_assessment_params(temperature=0.4))
        assert blob.assessment.params["temperature"] == 0.4

    def test_thinking_params_reach_the_stored_params(self) -> None:
        # validate_params replaces params with the model dump, so a param the model
        # does not declare is silently dropped before any mapper can see it.
        thinking = {"type": "enabled", "budget_tokens": 4096}
        blob = AssessmentConfigBlob.model_validate(
            _assessment_params(thinking=thinking, thinking_level="high")
        )
        assert blob.assessment.params["thinking"] == thinking
        assert blob.assessment.params["thinking_level"] == "high"


class TestInputSchemaValidators:
    def test_missing_input_schema_rejected(self) -> None:
        # No top-level input_schema; the rest of the blob is otherwise valid, so the
        # only failure is the mandatory top-level input_schema field.
        with pytest.raises(ValidationError):
            AssessmentConfigBlob.model_validate(
                {
                    "assessment": {
                        "provider": "openai",
                        "type": "text",
                        "params": {
                            "model": OPENAI_DEFAULT_MODEL,
                            "submission": "assess it",
                        },
                    }
                }
            )

    def test_empty_input_schema_rejected(self) -> None:
        with pytest.raises(ValidationError):
            AssessmentConfigBlob.model_validate(
                {
                    "input_schema": {},
                    "assessment": {
                        "provider": "openai",
                        "type": "text",
                        "params": {
                            "model": OPENAI_DEFAULT_MODEL,
                            "submission": "assess it",
                        },
                    },
                }
            )

    def test_column_without_type_rejected(self) -> None:
        with pytest.raises(ValidationError):
            AssessmentConfigBlob.model_validate(
                {
                    "input_schema": {"a": {"format": "url"}},
                    "assessment": {
                        "provider": "openai",
                        "type": "text",
                        "params": {
                            "model": OPENAI_DEFAULT_MODEL,
                            "submission": "assess it",
                        },
                    },
                }
            )

    def test_typed_columns_accepted(self) -> None:
        blob = AssessmentConfigBlob.model_validate(
            _assessment_params(
                input_schema={
                    "name": {"type": "text"},
                    "sheet": {"type": "pdf", "format": "url"},
                }
            )
        )
        assert set(blob.input_schema) == {"name", "sheet"}


def _blob_with_submissions(
    *,
    submission: str = "assess {a}",
    input_schema: dict | None = None,
    topic_submission: str | None = None,
) -> dict:
    params: dict = {
        "model": OPENAI_DEFAULT_MODEL,
        "submission": submission,
    }
    blob: dict = {
        "input_schema": input_schema or {"a": {"type": "text"}},
        "assessment": {"provider": "openai", "type": "text", "params": params},
    }
    if topic_submission is not None:
        blob["pre_filters"] = {
            "topic_relevance": {
                "provider": "openai",
                "params": {
                    "model": OPENAI_DEFAULT_MODEL,
                    "instructions": "on topic?",
                    "submission": topic_submission,
                },
                "stop_on_fail": True,
            }
        }
    return blob


class TestUnsupportedColumnTypeValidator:
    @pytest.mark.parametrize("provider", ["openai", "anthropic"])
    @pytest.mark.parametrize("column_type", ["audio", "video"])
    def test_media_column_rejected_for_unsupported_assessment_provider(
        self, provider: str, column_type: str
    ) -> None:
        blob = _blob_with_submissions(
            input_schema={"a": {"type": "text"}, "m": {"type": column_type}}
        )
        blob["assessment"]["provider"] = provider
        with pytest.raises(
            ValidationError, match=f"assessment provider '{provider}'.*: m"
        ):
            AssessmentConfigBlob.model_validate(blob)

    def test_media_column_rejected_for_unsupported_prefilter_provider(self) -> None:
        blob = _blob_with_submissions(
            input_schema={"a": {"type": "text"}, "m": {"type": "audio"}},
            topic_submission="rank {a}",
        )
        blob["assessment"]["provider"] = "google-gcp"
        with pytest.raises(
            ValidationError, match="pre_filter topic_relevance provider 'openai'"
        ):
            AssessmentConfigBlob.model_validate(blob)

    @pytest.mark.parametrize("provider", ["google", "google-aistudio", "google-gcp"])
    def test_media_column_accepted_for_google(self, provider: str) -> None:
        blob = _blob_with_submissions(
            input_schema={
                "a": {"type": "text"},
                "m": {"type": "audio"},
                "v": {"type": "video"},
            }
        )
        blob["assessment"]["provider"] = provider
        assert (
            AssessmentConfigBlob.model_validate(blob).input_schema["m"].type == "audio"
        )

    def test_image_and_pdf_columns_accepted_for_openai(self) -> None:
        blob = _blob_with_submissions(
            input_schema={
                "a": {"type": "text"},
                "i": {"type": "image"},
                "p": {"type": "pdf"},
            }
        )
        AssessmentConfigBlob.model_validate(blob)


class TestSubmissionPlaceholderValidator:
    def test_valid_assessment_and_prefilter_submission_passes(self) -> None:
        blob = AssessmentConfigBlob.model_validate(
            _blob_with_submissions(
                input_schema={"a": {"type": "text"}, "b": {"type": "text"}},
                submission="assess {a} and {b}",
                topic_submission="rank {b}",
            )
        )
        assert blob.assessment.params["submission"] == "assess {a} and {b}"
        assert blob.pre_filters.topic_relevance.params["submission"] == "rank {b}"

    def test_unknown_placeholder_in_assessment_submission_raises(self) -> None:
        with pytest.raises(ValidationError, match="assessment submission.*unknown"):
            AssessmentConfigBlob.model_validate(
                _blob_with_submissions(submission="assess {missing}")
            )

    def test_unknown_placeholder_in_prefilter_submission_raises(self) -> None:
        with pytest.raises(
            ValidationError, match="pre_filter topic_relevance submission.*unknown"
        ):
            AssessmentConfigBlob.model_validate(
                _blob_with_submissions(topic_submission="rank {missing}")
            )

    def test_missing_assessment_submission_raises(self) -> None:
        with pytest.raises(ValidationError):
            AssessmentConfigBlob.model_validate(
                {
                    "input_schema": {"a": {"type": "text"}},
                    "assessment": {
                        "provider": "openai",
                        "type": "text",
                        "params": {"model": OPENAI_DEFAULT_MODEL},
                    },
                }
            )

    def test_prefilter_submission_absent_is_accepted(self) -> None:
        blob = AssessmentConfigBlob.model_validate(
            {
                "input_schema": {"a": {"type": "text"}},
                "assessment": {
                    "provider": "openai",
                    "type": "text",
                    "params": {
                        "model": OPENAI_DEFAULT_MODEL,
                        "submission": "assess {a}",
                    },
                },
                "pre_filters": {
                    "topic_relevance": {
                        "provider": "openai",
                        "params": {
                            "model": OPENAI_DEFAULT_MODEL,
                            "instructions": "on topic?",
                        },
                        "stop_on_fail": True,
                    }
                },
            }
        )
        assert "submission" not in blob.pre_filters.topic_relevance.params


class TestAssessmentInputExtraForbid:
    def test_batch_input_rejects_query_key(self) -> None:
        with pytest.raises(ValidationError):
            BatchInput.model_validate({"query": "q", "data": [{"a": "1"}]})

    def test_batch_input_without_query_accepted(self) -> None:
        assert BatchInput.model_validate({"data": [{"a": "1"}]}).data == [{"a": "1"}]

    def test_response_input_rejects_query_key(self) -> None:
        with pytest.raises(ValidationError):
            ResponseInput.model_validate({"query": "hi", "data": {"a": "1"}})

    def test_response_input_without_query_accepted(self) -> None:
        assert ResponseInput.model_validate({"data": {"a": "1"}}).data == {"a": "1"}


class TestInputColumn:
    def test_type_required(self) -> None:
        with pytest.raises(ValidationError):
            InputColumn.model_validate({"format": "url"})

    def test_valid_type_accepted(self) -> None:
        col = InputColumn.model_validate({"type": "image", "format": "url"})
        assert col.type == "image"
        assert col.format == "url"

    def test_video_base64_rejected(self) -> None:
        with pytest.raises(ValidationError):
            InputColumn.model_validate({"type": "video", "format": "base64"})

    def test_audio_base64_rejected(self) -> None:
        with pytest.raises(ValidationError, match="'audio' input column must be url"):
            InputColumn.model_validate({"type": "audio", "format": "base64"})

    def test_audio_url_accepted(self) -> None:
        col = InputColumn.model_validate({"type": "audio", "format": "url"})
        assert col.type == "audio"

    def test_video_url_accepted(self) -> None:
        col = InputColumn.model_validate({"type": "video", "format": "url"})
        assert col.type == "video"


def _execution(db, auth, config):
    assessment = api.create_assessment(
        session=db,
        method=AssessmentMethod.RESPONSE,
        input={"data": {"a": "1"}},
        organization_id=auth.organization_id,
        project_id=auth.project_id,
    )
    return api.create_execution(
        session=db,
        assessment_id=assessment.id,
        config_id=config.id,
        config_version=1,
        total_items=1,
    )


class TestClaimAndFinishExecution:
    def test_claim_takes_a_pending_run_once(self, db) -> None:
        auth = get_user_test_auth_context(db)
        execution = _execution(db, auth, _config(db, auth.project_id))

        assert api.claim_execution(session=db, execution_id=execution.id) is True
        assert api.claim_execution(session=db, execution_id=execution.id) is False
        db.refresh(execution)
        assert execution.status == AssessmentStatus.PROCESSING

    def test_finish_skips_a_run_that_moved_on(self, db) -> None:
        auth = get_user_test_auth_context(db)
        execution = _execution(db, auth, _config(db, auth.project_id))
        api.claim_execution(session=db, execution_id=execution.id)

        assert (
            api.finish_execution(
                session=db,
                execution_id=execution.id,
                assessment_id=execution.assessment_id,
                from_status=AssessmentStatus.PENDING,
                status=AssessmentStatus.FAILED,
                state={"stage": "assessment"},
                error_message="boom",
            )
            is False
        )
        db.refresh(execution)
        assert execution.status == AssessmentStatus.PROCESSING

    def test_claim_of_a_missing_run_is_false(self, db) -> None:
        assert api.claim_execution(session=db, execution_id=10**9) is False

    @pytest.mark.parametrize(
        "start", [AssessmentStatus.PENDING, AssessmentStatus.PROCESSING]
    )
    def test_finish_records_an_unfinished_run_once(self, db, start) -> None:
        auth = get_user_test_auth_context(db)
        execution = _execution(db, auth, _config(db, auth.project_id))
        api.update_status(session=db, obj=execution, status=start)

        finish = {
            "session": db,
            "execution_id": execution.id,
            "assessment_id": execution.assessment_id,
            "from_status": start,
            "status": AssessmentStatus.FAILED,
            "state": {"stage": "assessment"},
            "error_message": "boom",
        }
        assert api.finish_execution(**finish) is True
        assert api.finish_execution(**finish | {"error_message": "again"}) is False

        db.refresh(execution)
        assert execution.status == AssessmentStatus.FAILED
        assert execution.error_message == "boom"
        assert db.get(Assessment, execution.assessment_id).status == (
            AssessmentStatus.FAILED
        )
        assert execution.execution == {"stage": "assessment"}


class TestReadAssessmentBlob:
    def _read(self, db, project_id, config_id, version=1):
        return api.read_assessment_blob(
            session=db, project_id=project_id, config_id=config_id, version=version
        )

    def test_second_read_comes_from_the_cache(self, db, isolated_cache) -> None:
        auth = get_user_test_auth_context(db)
        config = _config(db, auth.project_id)

        first = self._read(db, auth.project_id, config.id)
        assert len(isolated_cache.store) == 1
        version = ConfigVersionCrud(
            session=db, config_id=config.id, project_id=auth.project_id
        ).exists_or_raise(1)
        version.config_blob = {}
        db.add(version)
        db.commit()

        assert self._read(db, auth.project_id, config.id) == first

    def test_another_projects_config_is_not_found(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _config(db, auth.project_id)
        self._read(db, auth.project_id, config.id)

        other = create_test_project(db)
        with pytest.raises(HTTPException) as exc:
            self._read(db, other.id, config.id)
        assert exc.value.status_code == 404

    def test_non_assessment_config_is_422(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = create_test_config(db, project_id=auth.project_id)

        with pytest.raises(HTTPException) as exc:
            self._read(db, auth.project_id, config.id)
        assert exc.value.status_code == 422

    def test_deleting_the_version_evicts_it(self, db, isolated_cache) -> None:
        auth = get_user_test_auth_context(db)
        config = _config(db, auth.project_id)
        self._read(db, auth.project_id, config.id)

        ConfigVersionCrud(
            session=db, config_id=config.id, project_id=auth.project_id
        ).delete_or_raise(1)

        assert isolated_cache.store == {}
        with pytest.raises(HTTPException) as exc:
            self._read(db, auth.project_id, config.id)
        assert exc.value.status_code == 404

    def test_deleting_the_config_evicts_its_versions(self, db, isolated_cache) -> None:
        auth = get_user_test_auth_context(db)
        config = _config(db, auth.project_id)
        self._read(db, auth.project_id, config.id)

        ConfigCrud(session=db, project_id=auth.project_id).delete_or_raise(config.id)

        assert isolated_cache.store == {}
        with pytest.raises(HTTPException) as exc:
            self._read(db, auth.project_id, config.id)
        assert exc.value.status_code == 404


class TestIsConfigVersionActive:
    def _active(self, db, project_id, config_id, version=1):
        return api.is_config_version_active(
            session=db, project_id=project_id, config_id=config_id, version=version
        )

    def test_saved_version_is_active(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _config(db, auth.project_id)
        assert self._active(db, auth.project_id, config.id)

    def test_missing_version_or_other_project_is_not_active(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _config(db, auth.project_id)
        assert not self._active(db, auth.project_id, config.id, version=2)
        assert not self._active(db, create_test_project(db).id, config.id)

    def test_deleted_version_is_not_active(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _config(db, auth.project_id)
        ConfigVersionCrud(
            session=db, config_id=config.id, project_id=auth.project_id
        ).delete_or_raise(1)
        assert not self._active(db, auth.project_id, config.id)

    def test_deleted_config_is_not_active(self, db) -> None:
        auth = get_user_test_auth_context(db)
        config = _config(db, auth.project_id)
        ConfigCrud(session=db, project_id=auth.project_id).delete_or_raise(config.id)
        assert not self._active(db, auth.project_id, config.id)
