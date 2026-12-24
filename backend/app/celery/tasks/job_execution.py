"""Celery task definitions, split across priority queues.

`default` (every task below except the `evaluations` ones), ordered by the
per-task `priority`:

    9  LLM call + LLM chain (run_llm_job, run_llm_chain_job, run_guardrails_job,
       run_chatbot_session_message, run_duplicate_detection,
       fail_duplicate_detection)
    6  Prompt improvement + iteration graph (run_prompt_improvement,
       run_evaluation_iteration_graph_step)
    2  Everything else (collections, assessment)
    1  Notifications (send_eval_completion_notification)

`evaluations`, ordered the same way:

    9  Fast evaluation (run_evaluation_fast_chunk, run_evaluation_fast_aggregate)
    2  STT evaluation (run_stt_batch_submission, run_stt_metric_computation) and
       TTS evaluation (run_tts_batch_submission, run_tts_sync_generation,
       run_tts_result_processing)

A fast eval fans out into many chunk tasks at once, and STT/TTS evaluation
holds worker slots for long stretches (synthesizing every row, downloading and
uploading every batch result, computing metrics over a whole run); priority
only reorders messages still waiting in a queue, so on a shared queue that work
occupies every worker slot and delays priority-9 LLM jobs. A separate queue
with its own worker pool makes the isolation physical.

`dedup` (run_duplicate_detection, fail_duplicate_detection) and
`assessment_response` (run_assessment_response, fail_assessment_response) each
hold only their own tasks, so their workers can be sized and scaled apart.

Every queue is declared with `x-max-priority=10`. Higher priority drains first;
within the same priority, delivery is FIFO.
"""

import logging
from typing import TYPE_CHECKING
from uuid import UUID

from asgi_correlation_id import correlation_id
from celery import Task, current_task
from gevent import Timeout
from opentelemetry import context as otel_context
from opentelemetry import propagate, trace
from opentelemetry.context import Context
from sqlalchemy.exc import OperationalError

from app.celery.celery_app import (
    ASSESSMENT_RESPONSE_QUEUE,
    DEDUP_QUEUE,
    EVALUATIONS_QUEUE,
    celery_app,
)
from app.celery.utils import gevent_timeout
from app.core.config import settings
from app.core.telemetry import LogModuleEnum, log_context

if TYPE_CHECKING:
    from app.services.notifications.eval_completion import (
        EvalCompletionCallbackResult,
    )

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)

# Sentinel correlation id used when no trace id is propagated from the
# enqueueing request. Matches the codebase-wide "N/A" default (see
# app/core/logger.py and app/celery/utils.py).
DEFAULT_TRACE_ID = "N/A"

SENTRY_NO_PROPAGATE_HEADERS: dict[str, bool] = {"sentry-propagate-traces": False}


def _set_trace(trace_id: str) -> None:
    correlation_id.set(trace_id)
    logger.info(f"[_set_trace] Set correlation ID: {trace_id}")


@celery_app.task(bind=True, queue="default", priority=9)
@gevent_timeout(settings.CELERY_TASK_SOFT_TIME_LIMIT, "run_llm_job")
def run_llm_job(self, project_id: int, job_id: str, trace_id: str, **kwargs):
    from app.services.llm.jobs import execute_job

    _set_trace(trace_id)
    return execute_job(
        project_id=project_id,
        job_id=job_id,
        task_id=current_task.request.id,
        task_instance=self,
        **kwargs,
    )


@celery_app.task(bind=True, queue="default", priority=9)
@gevent_timeout(settings.CELERY_TASK_SOFT_TIME_LIMIT, "run_llm_chain_job")
def run_llm_chain_job(self, project_id: int, job_id: str, trace_id: str, **kwargs):
    from app.services.llm.jobs import execute_chain_job

    _set_trace(trace_id)
    return execute_chain_job(
        project_id=project_id,
        job_id=job_id,
        task_id=current_task.request.id,
        task_instance=self,
        **kwargs,
    )


@celery_app.task(bind=True, queue="default", priority=9)
@gevent_timeout(settings.CELERY_TASK_SOFT_TIME_LIMIT, "run_guardrails_job")
def run_guardrails_job(self, project_id: int, job_id: str, trace_id: str, **kwargs):
    from app.services.guardrails.jobs import execute_job

    _set_trace(trace_id)
    return execute_job(
        project_id=project_id,
        job_id=job_id,
        task_id=current_task.request.id,
        task_instance=self,
        **kwargs,
    )


@celery_app.task(bind=True, queue="default", priority=2)
@gevent_timeout(settings.CELERY_TASK_SOFT_TIME_LIMIT, "run_collection_setup_job")
def run_collection_setup_job(
    self, project_id: int, job_id: str, trace_id: str, **kwargs
):
    from app.services.collections.create_collection import execute_setup_job

    _set_trace(trace_id)
    return execute_setup_job(
        project_id=project_id,
        job_id=job_id,
        task_id=current_task.request.id,
        task_instance=self,
        **kwargs,
    )


@celery_app.task(bind=True, queue="default", priority=2)
@gevent_timeout(settings.CELERY_TASK_SOFT_TIME_LIMIT, "run_collection_batch_job")
def run_collection_batch_job(
    self, project_id: int, job_id: str, trace_id: str, **kwargs
):
    from app.services.collections.create_collection import execute_batch_job

    _set_trace(trace_id)
    return execute_batch_job(
        project_id=project_id,
        job_id=job_id,
        task_id=current_task.request.id,
        task_instance=self,
        **kwargs,
    )


@celery_app.task(bind=True, queue="default", priority=2)
@gevent_timeout(settings.CELERY_TASK_SOFT_TIME_LIMIT, "run_delete_collection_job")
def run_delete_collection_job(
    self, project_id: int, job_id: str, trace_id: str, **kwargs
):
    from app.services.collections.delete_collection import execute_job

    _set_trace(trace_id)
    return execute_job(
        project_id=project_id,
        job_id=job_id,
        task_id=current_task.request.id,
        task_instance=self,
        **kwargs,
    )


# Priority 6: user-blocking interactive prompt iteration in the
# evaluation domain, above default batch work but below core LLM call/chain jobs.
@celery_app.task(bind=True, queue="default", priority=6)
@gevent_timeout(settings.CELERY_TASK_SOFT_TIME_LIMIT, "run_prompt_improvement")
def run_prompt_improvement(self, project_id: int, job_id: str, trace_id: str, **kwargs):
    from app.services.evaluations.prompt_improvement import execute_prompt_improvement

    _set_trace(trace_id)
    return execute_prompt_improvement(
        project_id=project_id,
        job_id=job_id,
        task_id=current_task.request.id,
        **kwargs,
    )


@celery_app.task(bind=True, queue=EVALUATIONS_QUEUE, priority=2)
@gevent_timeout(settings.CELERY_TASK_SOFT_TIME_LIMIT, "run_stt_batch_submission")
def run_stt_batch_submission(
    self, project_id: int, job_id: str, trace_id: str, **kwargs
):
    from app.services.stt_evaluations.batch_job import execute_batch_submission

    _set_trace(trace_id)
    return execute_batch_submission(
        project_id=project_id,
        job_id=job_id,
        task_id=current_task.request.id,
        task_instance=self,
        **kwargs,
    )


@celery_app.task(bind=True, queue=EVALUATIONS_QUEUE, priority=2)
@gevent_timeout(settings.CELERY_TASK_SOFT_TIME_LIMIT, "run_stt_metric_computation")
def run_stt_metric_computation(
    self, project_id: int, job_id: str, trace_id: str, **kwargs
):
    from app.services.stt_evaluations.metric_job import execute_metric_computation

    _set_trace(trace_id)
    return execute_metric_computation(
        project_id=project_id,
        job_id=job_id,
        task_id=current_task.request.id,
        task_instance=self,
        **kwargs,
    )


@celery_app.task(bind=True, queue=EVALUATIONS_QUEUE, priority=2)
@gevent_timeout(settings.CELERY_TASK_SOFT_TIME_LIMIT, "run_tts_batch_submission")
def run_tts_batch_submission(
    self, project_id: int, job_id: str, trace_id: str, **kwargs
):
    from app.services.tts_evaluations.batch_job import execute_batch_submission

    _set_trace(trace_id)
    return execute_batch_submission(
        project_id=project_id,
        job_id=job_id,
        task_id=current_task.request.id,
        task_instance=self,
        **kwargs,
    )


@celery_app.task(bind=True, queue="default", priority=2)
@gevent_timeout(settings.CELERY_TASK_SOFT_TIME_LIMIT, "run_assessment_pipeline")
def run_assessment_pipeline(
    self,
    run_id: int,
    organization_id: int,
    project_id: int,
    trace_id: str,
    **kwargs,
):
    from app.services.assessment.tasks import execute_assessment_pipeline

    _set_trace(trace_id)
    return execute_assessment_pipeline(
        run_id=run_id,
        organization_id=organization_id,
        project_id=project_id,
    )


@celery_app.task(
    bind=True,
    queue="default",
    priority=2,
    autoretry_for=(Exception, Timeout),
    retry_backoff=True,
    # A task whose worker is lost is acked, not re-queued, so it cannot redeliver in a loop.
    reject_on_worker_lost=False,
)
@gevent_timeout(settings.CELERY_TASK_SOFT_TIME_LIMIT, "run_assessment_api_batch")
def run_assessment_api_batch(
    self,
    execution_id: int,
    organization_id: int,
    project_id: int,
    trace_id: str,
    **kwargs,
):
    """Run one step of the BATCH API-client staged pipeline.

    Self-re-enqueues while a stage is in flight; idempotent, so a failed task is retried.
    """
    from app.services.assessment.api.batch import (
        POLL_COUNTDOWN_SECONDS,
        run_batch_stage,
    )

    _set_trace(trace_id)
    result = run_batch_stage(
        execution_id=execution_id,
        organization_id=organization_id,
        project_id=project_id,
    )
    if result and result.get("requeue"):
        self.apply_async(
            kwargs={
                "execution_id": execution_id,
                "organization_id": organization_id,
                "project_id": project_id,
                "trace_id": trace_id,
            },
            countdown=POLL_COUNTDOWN_SECONDS,
            headers=SENTRY_NO_PROPAGATE_HEADERS.copy(),
        )
    return result


@celery_app.task(bind=True, queue=ASSESSMENT_RESPONSE_QUEUE, priority=2)
@gevent_timeout(settings.CELERY_TASK_SOFT_TIME_LIMIT, "run_assessment_response")
def run_assessment_response(self, execution_id: int, trace_id: str, **kwargs):
    """Run a RESPONSE assessment end to end and deliver its result by callback."""
    from app.services.assessment.api.response import run_response_assessment

    _set_trace(trace_id)
    recheck_in = run_response_assessment(execution_id=execution_id)
    if recheck_in is not None:
        _schedule_response_recheck(
            self.request.id,
            execution_id=execution_id,
            trace_id=trace_id,
            countdown=recheck_in,
        )


@celery_app.task(
    bind=True,
    queue=ASSESSMENT_RESPONSE_QUEUE,
    priority=2,
    # A transient DB error must not leave the run PROCESSING with no callback.
    autoretry_for=(OperationalError,),
    retry_backoff=True,
)
@gevent_timeout(settings.CELERY_TASK_SOFT_TIME_LIMIT, "fail_assessment_response")
def fail_assessment_response(
    self, failed_task_id: str, *, execution_id: int, trace_id: str
) -> None:
    """link_error handler of run_assessment_response: fail the run its task abandoned."""
    from app.services.assessment.api.response import fail_interrupted

    _set_trace(trace_id)
    recheck_in = fail_interrupted(execution_id=execution_id)
    if recheck_in is not None:
        # A fresh task, so the recheck does not spend the OperationalError retry budget.
        _schedule_response_recheck(
            failed_task_id,
            execution_id=execution_id,
            trace_id=trace_id,
            countdown=recheck_in,
        )


def _schedule_response_recheck(
    failed_task_id: str, *, execution_id: int, trace_id: str, countdown: int
) -> None:
    """Run fail_assessment_response once the run would count as abandoned."""
    fail_assessment_response.apply_async(
        args=[failed_task_id],
        kwargs={"execution_id": execution_id, "trace_id": trace_id},
        countdown=countdown,
    )


@celery_app.task(
    bind=True,
    queue=DEDUP_QUEUE,
    priority=9,
    # A lost worker fails the task, so its link_error handler runs instead of a silent requeue.
    reject_on_worker_lost=False,
)
@gevent_timeout(settings.CELERY_TASK_SOFT_TIME_LIMIT, "run_duplicate_detection")
def run_duplicate_detection(self, assessment_id: str, trace_id: str, **kwargs):
    """Run a duplicate-detection job end to end and deliver its result by callback."""
    from app.services.assessment.duplicate_detection import service

    _set_trace(trace_id)
    return service.run_duplicate_detection(assessment_id=UUID(assessment_id))


@celery_app.task(queue=DEDUP_QUEUE, priority=9)
def fail_duplicate_detection(
    failed_task_id: str,
    *,
    assessment_id: str,
    trace_id: str,
    trace_headers: dict[str, str],
) -> None:
    """link_error handler of run_duplicate_detection: fail the job its task left unfinished."""
    from app.services.assessment.duplicate_detection import service

    _set_trace(trace_id)

    # This task is sent outside any span, so it continues the request's trace from the
    # headers. Attached rather than passed to the span: Sentry stamps a finished
    # transaction with whichever span is current, which must not be this task's own.
    token = otel_context.attach(propagate.extract(trace_headers, context=Context()))

    try:
        with tracer.start_as_current_span("duplicate_detection.fail_interrupted"):
            service.fail_interrupted(assessment_id=UUID(assessment_id))
    finally:
        otel_context.detach(token)


@celery_app.task(bind=True, queue=EVALUATIONS_QUEUE, priority=2)
@gevent_timeout(settings.CELERY_TASK_SOFT_TIME_LIMIT, "run_tts_result_processing")
def run_tts_result_processing(
    self, project_id: int, job_id: str, trace_id: str, **kwargs
):
    from app.services.tts_evaluations.batch_result_processing import (
        execute_tts_result_processing,
    )

    _set_trace(trace_id)
    return execute_tts_result_processing(
        project_id=project_id,
        job_id=job_id,
        task_id=current_task.request.id,
        task_instance=self,
        **kwargs,
    )


@celery_app.task(bind=True, queue=EVALUATIONS_QUEUE, priority=2)
@gevent_timeout(settings.CELERY_TASK_SOFT_TIME_LIMIT, "run_tts_sync_generation")
def run_tts_sync_generation(
    self, project_id: int, job_id: str, trace_id: str, **kwargs
):
    from app.services.tts_evaluations.sync_generation import (
        execute_tts_sync_generation,
    )

    _set_trace(trace_id)
    return execute_tts_sync_generation(
        project_id=project_id,
        job_id=job_id,
        task_id=current_task.request.id,
        task_instance=self,
        **kwargs,
    )


# Longer limits than the default: the chunk waits out provider outages in retry waves.
@celery_app.task(
    bind=True,
    queue=EVALUATIONS_QUEUE,
    priority=9,
    soft_time_limit=settings.EVAL_FAST_CHUNK_TIME_LIMIT_SECONDS,
    time_limit=settings.EVAL_FAST_CHUNK_TIME_LIMIT_SECONDS,
)
@gevent_timeout(
    settings.EVAL_FAST_CHUNK_TIME_LIMIT_SECONDS, "run_evaluation_fast_chunk"
)
def run_evaluation_fast_chunk(
    self: Task,
    eval_run_id: int,
    chunk_index: int,
    trace_id: str = DEFAULT_TRACE_ID,
) -> None:
    """Run one responses chunk of a fast EvaluationRun.

    Idempotent: the chunk is skipped when its (eval_run, chunk_index) batch_job
    already has a raw_output_url, so Celery redelivery never re-charges OpenAI.
    """
    from app.services.evaluations.fast import execute_fast_evaluation_chunk

    _set_trace(trace_id)
    logger.info(
        f"[run_evaluation_fast_chunk] Starting fast eval chunk | "
        f"eval_run_id={eval_run_id} | chunk_index={chunk_index} | "
        f"task_id={current_task.request.id}"
    )

    with log_context(module=LogModuleEnum.FASTEVALS):
        return execute_fast_evaluation_chunk(
            eval_run_id=eval_run_id, chunk_index=chunk_index
        )


@celery_app.task(bind=True, queue=EVALUATIONS_QUEUE, priority=9)
@gevent_timeout(settings.CELERY_TASK_SOFT_TIME_LIMIT, "run_evaluation_fast_aggregate")
def run_evaluation_fast_aggregate(
    self: Task, eval_run_id: int, trace_id: str = DEFAULT_TRACE_ID
) -> None:
    """Fan-in: merge the response chunks then run embeddings + scoring.

    Enqueued once by the cron barrier after every chunk has completed.
    Idempotent: each stage is skipped on retry when its `batch_job` marker is
    set, so redelivery never re-does completed work.
    """
    from app.services.evaluations.fast import execute_fast_evaluation_aggregate

    _set_trace(trace_id)
    logger.info(
        f"[run_evaluation_fast_aggregate] Starting fast eval aggregate | "
        f"eval_run_id={eval_run_id} | task_id={current_task.request.id}"
    )

    with log_context(module=LogModuleEnum.FASTEVALS):
        return execute_fast_evaluation_aggregate(eval_run_id=eval_run_id)


# Priority 6 (fast-eval tier): same band as run_prompt_improvement — one graph
# step per invocation is either a cheap status re-check (re-interrupts) or the
# same-cost work run_prompt_improvement/run_evaluation_fast_* already does.
@celery_app.task(bind=True, queue="default", priority=6)
@gevent_timeout(
    settings.CELERY_TASK_SOFT_TIME_LIMIT, "run_evaluation_iteration_graph_step"
)
def run_evaluation_iteration_graph_step(
    self,
    iteration_run_id: int,
    resume: bool,
    organization_id: int,
    project_id: int,
    trace_id: str = DEFAULT_TRACE_ID,
    **kwargs,
):
    """Advance one step of an evaluation-iteration LangGraph loop.

    `resume=False` (kickoff) invokes the graph with a fresh initial state built
    from `kwargs` (`max_rounds`, `config_version`) + the thin tracking row;
    `resume=True` (cron tick) sends `Command(resume=True)` to the persisted
    checkpoint. Either call returns once the graph re-interrupts or reaches
    `finalize_node` — see `execute_evaluation_iteration_graph_step`.
    """
    from app.services.evaluations.iteration_graph import (
        execute_evaluation_iteration_graph_step,
    )

    _set_trace(trace_id)
    logger.info(
        f"[run_evaluation_iteration_graph_step] Starting | "
        f"iteration_run_id={iteration_run_id} | resume={resume} | "
        f"task_id={current_task.request.id}"
    )
    return execute_evaluation_iteration_graph_step(
        iteration_run_id=iteration_run_id,
        resume=resume,
        organization_id=organization_id,
        project_id=project_id,
        **kwargs,
    )


@celery_app.task(bind=True, queue="default", priority=1)
@gevent_timeout(
    settings.CELERY_TASK_SOFT_TIME_LIMIT, "send_eval_completion_notification"
)
def send_eval_completion_notification(
    self, evaluation_id: int, trace_id: str = DEFAULT_TRACE_ID
) -> dict:
    """
    Fan out a completion notification for an eval run to every project member.

    Idempotency: the `notification` table acts as the guard — see
    `app.services.notifications.eval_completion.execute_eval_completion_notification`
    for the full flow (it bails out if rows already exist for this
    entity_type/entity_id/notification_type).
    """
    from app.services.notifications.eval_completion import (
        execute_eval_completion_notification,
    )

    _set_trace(trace_id)
    return execute_eval_completion_notification(evaluation_id=evaluation_id)


@celery_app.task(bind=True, queue="default", priority=1)
@gevent_timeout(settings.CELERY_TASK_SOFT_TIME_LIMIT, "send_eval_completion_callback")
def send_eval_completion_callback(
    self: Task, evaluation_id: int, trace_id: str = DEFAULT_TRACE_ID
) -> "EvalCompletionCallbackResult":
    """POST the run's status to its registered webhook once it is terminal."""
    from app.services.notifications.eval_completion import (
        execute_eval_completion_callback,
    )

    _set_trace(trace_id)
    return execute_eval_completion_callback(evaluation_id=evaluation_id)


@celery_app.task(bind=True, queue="default", priority=9)
@gevent_timeout(settings.CELERY_TASK_SOFT_TIME_LIMIT, "run_chatbot_session_message")
def run_chatbot_session_message(
    self: Task,
    session_id: str,
    organization_id: int,
    project_id: int,
    webhook_url: str,
    trace_id: str,
) -> None:
    """Idempotency: the service skips the turn if the transcript already ends
    on an assistant reply, so a redelivery doesn't re-bill or double-reply."""
    from app.services.chatbot.session import process_chatbot_session_message

    _set_trace(trace_id)
    return process_chatbot_session_message(
        session_id=UUID(session_id),
        organization_id=organization_id,
        project_id=project_id,
        webhook_url=webhook_url,
    )
