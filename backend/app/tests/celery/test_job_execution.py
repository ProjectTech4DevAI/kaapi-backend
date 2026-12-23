from unittest.mock import patch
from uuid import uuid4

import pytest

from app.celery.celery_app import ASSESSMENT_RESPONSE_QUEUE, celery_app
from app.celery.tasks import job_execution

SENTINEL = object()


@pytest.mark.parametrize(
    ("task_name", "service_target"),
    [
        ("run_llm_job", "app.services.llm.jobs.execute_job"),
        ("run_llm_chain_job", "app.services.llm.jobs.execute_chain_job"),
        ("run_guardrails_job", "app.services.guardrails.jobs.execute_job"),
        (
            "run_collection_setup_job",
            "app.services.collections.create_collection.execute_setup_job",
        ),
        (
            "run_collection_batch_job",
            "app.services.collections.create_collection.execute_batch_job",
        ),
        (
            "run_delete_collection_job",
            "app.services.collections.delete_collection.execute_job",
        ),
        (
            "run_prompt_improvement",
            "app.services.evaluations.prompt_improvement.execute_prompt_improvement",
        ),
        (
            "run_stt_batch_submission",
            "app.services.stt_evaluations.batch_job.execute_batch_submission",
        ),
        (
            "run_stt_metric_computation",
            "app.services.stt_evaluations.metric_job.execute_metric_computation",
        ),
        (
            "run_tts_batch_submission",
            "app.services.tts_evaluations.batch_job.execute_batch_submission",
        ),
        (
            "run_tts_result_processing",
            "app.services.tts_evaluations.batch_result_processing.execute_tts_result_processing",
        ),
    ],
)
class TestJobWrappers:
    def test_returns_service_result(self, task_name, service_target):
        task = getattr(job_execution, task_name)
        with (
            patch.object(job_execution, "_set_trace", lambda trace_id: None),
            patch(service_target, return_value=SENTINEL),
        ):
            result = task(project_id=1, job_id="job-1", trace_id="trace-1")

        assert result is SENTINEL


@pytest.mark.parametrize(
    ("task_name", "service_target", "task_kwargs"),
    [
        (
            "run_evaluation_fast_chunk",
            "app.services.evaluations.fast.execute_fast_evaluation_chunk",
            {"eval_run_id": 7, "chunk_index": 2},
        ),
        (
            "run_evaluation_fast_aggregate",
            "app.services.evaluations.fast.execute_fast_evaluation_aggregate",
            {"eval_run_id": 7},
        ),
        (
            "run_evaluation_iteration_graph_step",
            "app.services.evaluations.iteration_graph.execute_evaluation_iteration_graph_step",
            {
                "iteration_run_id": 3,
                "resume": True,
                "organization_id": 1,
                "project_id": 2,
            },
        ),
    ],
)
def test_evaluation_task_sets_trace_and_returns_service_result(
    task_name, service_target, task_kwargs
):
    task = getattr(job_execution, task_name)
    with patch(service_target, return_value=SENTINEL):
        result = task(trace_id="trace-1", **task_kwargs)

    assert result is SENTINEL
    assert job_execution.correlation_id.get() == "trace-1"


def test_assessment_pipeline_returns_service_result():
    with (
        patch.object(job_execution, "_set_trace", lambda trace_id: None),
        patch(
            "app.services.assessment.tasks.execute_assessment_pipeline",
            return_value=SENTINEL,
        ),
    ):
        result = job_execution.run_assessment_pipeline(
            run_id=1, organization_id=2, project_id=3, trace_id="trace-1"
        )

    assert result is SENTINEL


class TestAssessmentApiBatchReenqueue:
    def _run(self, requeue: bool):
        with (
            patch.object(job_execution, "_set_trace", lambda trace_id: None),
            patch(
                "app.services.assessment.api.batch.run_batch_stage",
                return_value={"requeue": requeue},
            ),
            patch.object(
                job_execution.run_assessment_api_batch, "apply_async"
            ) as apply_async,
        ):
            job_execution.run_assessment_api_batch(
                execution_id=1, organization_id=2, project_id=3, trace_id="trace-1"
            )
        return apply_async

    def test_reenqueue_passes_no_propagate_header(self):
        apply_async = self._run(requeue=True)

        apply_async.assert_called_once()
        assert apply_async.call_args.kwargs["headers"] == {
            "sentry-propagate-traces": False
        }

    def test_no_reenqueue_when_stage_not_requeued(self):
        apply_async = self._run(requeue=False)

        apply_async.assert_not_called()


class TestRunAssessmentResponse:
    def test_runs_the_service_for_the_execution(self):
        received: list[int] = []
        with (
            patch.object(job_execution, "_set_trace", lambda trace_id: None),
            patch(
                "app.services.assessment.api.response.run_response_assessment",
                lambda *, execution_id: received.append(execution_id),
            ),
        ):
            job_execution.run_assessment_response(execution_id=7, trace_id="trace-1")

        assert received == [7]

    def test_schedules_a_recheck_when_the_run_may_still_be_running(self):
        with (
            patch.object(job_execution, "_set_trace", lambda trace_id: None),
            patch(
                "app.services.assessment.api.response.run_response_assessment",
                return_value=42,
            ),
            patch.object(
                job_execution.fail_assessment_response, "apply_async"
            ) as apply_async,
        ):
            job_execution.run_assessment_response(execution_id=7, trace_id="trace-1")

        assert apply_async.call_args.kwargs["countdown"] == 42
        assert apply_async.call_args.kwargs["kwargs"] == {
            "execution_id": 7,
            "trace_id": "trace-1",
        }


class TestFailAssessmentResponse:
    def test_fails_the_interrupted_execution(self):
        received: list[int] = []
        with (
            patch.object(job_execution, "_set_trace", lambda trace_id: None),
            patch(
                "app.services.assessment.api.response.fail_interrupted",
                lambda *, execution_id: received.append(execution_id),
            ),
        ):
            job_execution.fail_assessment_response(
                "failed-task-id", execution_id=7, trace_id="trace-1"
            )

        assert received == [7]

    def test_reenqueues_while_the_run_may_still_be_running(self):
        with (
            patch.object(job_execution, "_set_trace", lambda trace_id: None),
            patch(
                "app.services.assessment.api.response.fail_interrupted",
                return_value=42,
            ),
            patch.object(
                job_execution.fail_assessment_response, "apply_async"
            ) as apply_async,
            patch.object(job_execution.fail_assessment_response, "retry") as retry,
        ):
            job_execution.fail_assessment_response(
                "failed-task-id", execution_id=7, trace_id="trace-1"
            )

        retry.assert_not_called()
        assert apply_async.call_args.kwargs["countdown"] == 42
        assert apply_async.call_args.kwargs["args"] == ["failed-task-id"]


class TestRunChatbotSessionMessage:
    def test_hands_service_a_uuid_session_id(self):
        session_id = uuid4()
        received: list[dict] = []
        with (
            patch.object(job_execution, "_set_trace", lambda trace_id: None),
            patch(
                "app.services.chatbot.session.process_chatbot_session_message",
                lambda **kwargs: received.append(kwargs),
            ),
        ):
            job_execution.run_chatbot_session_message(
                session_id=str(session_id),
                organization_id=2,
                project_id=3,
                webhook_url="https://hooks.example.com/chatbot",
                trace_id="trace-1",
            )

        assert received == [
            {
                "session_id": session_id,
                "organization_id": 2,
                "project_id": 3,
                "webhook_url": "https://hooks.example.com/chatbot",
            }
        ]


class TestRunDuplicateDetection:
    def test_runs_the_service_for_the_job(self):
        job_id = uuid4()
        received: list = []
        with (
            patch.object(job_execution, "_set_trace", lambda trace_id: None),
            patch(
                "app.services.assessment.duplicate_detection.service.run_duplicate_detection",
                lambda *, assessment_id: received.append(assessment_id),
            ),
        ):
            job_execution.run_duplicate_detection(
                assessment_id=str(job_id), trace_id="trace-1"
            )

        assert received == [job_id]


class TestFailDuplicateDetection:
    def _request_trace(self) -> tuple[int, dict[str, str]]:
        from opentelemetry import propagate, trace
        from opentelemetry.trace import (
            NonRecordingSpan,
            SpanContext,
            TraceFlags,
        )

        trace_id = 0x4C53557F3479295AB5D96C9A6EC0F05D
        request = trace.set_span_in_context(
            NonRecordingSpan(
                SpanContext(
                    trace_id=trace_id,
                    span_id=0x1234567890ABCDEF,
                    is_remote=True,
                    trace_flags=TraceFlags(TraceFlags.SAMPLED),
                )
            )
        )
        headers: dict[str, str] = {}
        propagate.inject(headers, context=request)
        return trace_id, headers

    def test_fails_the_job_inside_the_requests_trace(self):
        from opentelemetry import trace

        job_id = uuid4()
        trace_id, headers = self._request_trace()
        received: list = []

        def _fail(*, assessment_id):
            received.append(
                (assessment_id, trace.get_current_span().get_span_context().trace_id)
            )

        with (
            patch.object(job_execution, "_set_trace", lambda trace_id: None),
            patch(
                "app.services.assessment.duplicate_detection.service.fail_interrupted",
                _fail,
            ),
        ):
            # Celery calls a link_error handler with the failed task's id first.
            job_execution.fail_duplicate_detection(
                "failed-task-id",
                assessment_id=str(job_id),
                trace_id="trace-1",
                trace_headers=headers,
            )

        assert received == [(job_id, trace_id)]

    def test_leaves_no_trace_context_behind(self):
        from opentelemetry import trace

        _, headers = self._request_trace()
        with (
            patch.object(job_execution, "_set_trace", lambda trace_id: None),
            patch(
                "app.services.assessment.duplicate_detection.service.fail_interrupted",
                lambda *, assessment_id: None,
            ),
        ):
            job_execution.fail_duplicate_detection(
                "failed-task-id",
                assessment_id=str(uuid4()),
                trace_id="trace-1",
                trace_headers=headers,
            )

        # A leaked context would put the worker's next task into this request's trace.
        assert not trace.get_current_span().get_span_context().is_valid


@pytest.mark.parametrize(
    "task",
    [job_execution.run_assessment_response, job_execution.fail_assessment_response],
    ids=lambda task: task.name.rsplit(".", 1)[-1],
)
def test_response_tasks_route_to_the_assessment_response_queue(task) -> None:
    route = celery_app.amqp.router.route(task._get_exec_options(), task.name)
    assert route["queue"].name == ASSESSMENT_RESPONSE_QUEUE
    assert route["queue"].routing_key == ASSESSMENT_RESPONSE_QUEUE
