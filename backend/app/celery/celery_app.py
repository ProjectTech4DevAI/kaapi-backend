import logging

from celery import Celery
from celery.signals import (
    setup_logging,
    task_failure,
    task_postrun,
    task_prerun,
    worker_init,
    worker_process_init,
    worker_process_shutdown,
    worker_shutdown,
)
from kombu import Exchange, Queue

from app.core.config import settings
from app.core.logger import configure_logging

logger = logging.getLogger(__name__)
_telemetry_initialized = False
_sentry_initialized = False
_flush_hook_registered = False


@setup_logging.connect
def configure_celery_logging(**_: object) -> None:
    configure_logging(service_name="kaapi-celery")


def _initialize_worker_observability() -> None:
    global _telemetry_initialized, _sentry_initialized, _flush_hook_registered

    configure_logging(service_name="kaapi-celery")

    if settings.SENTRY_DSN and not _sentry_initialized:
        import sentry_sdk
        from sentry_sdk.integrations.celery import CeleryIntegration
        from sentry_sdk.integrations.httpx import HttpxIntegration
        from sentry_sdk.integrations.sqlalchemy import SqlalchemyIntegration

        from app.core.telemetry import init_sentry
        from app.core.telemetry.constants import TENANT_ORG_ID, TENANT_PROJECT_ID

        init_sentry(
            integrations=[
                CeleryIntegration(propagate_traces=True, monitor_beat_tasks=False)
            ],
            disabled_integrations=[SqlalchemyIntegration(), HttpxIntegration()],
        )

        @task_prerun.connect(weak=False)
        def _tag_sentry_task(
            task: "celery.Task",  # type: ignore[name-defined]
            kwargs: dict[str, object] | None = None,
            **_: object,
        ) -> None:
            """Tag the task's Sentry scope with its name and tenant so Issues can be filtered by both."""
            sentry_sdk.set_tag("celery.task_name", task.name)
            task_kwargs = kwargs or {}
            for tag, key in (
                (TENANT_PROJECT_ID, "project_id"),
                (TENANT_ORG_ID, "organization_id"),
            ):
                if task_kwargs.get(key) is not None:
                    sentry_sdk.set_tag(tag, str(task_kwargs[key]))

        _sentry_initialized = True

    if settings.OTEL_ENABLED and not _telemetry_initialized:
        from app.core.telemetry import flush_telemetry, setup_telemetry

        setup_telemetry(service_name="kaapi-celery")

        if not _flush_hook_registered:
            # Flushing per task held each task's slot for the Sentry round-trip, capping throughput.
            @worker_process_shutdown.connect(weak=False)
            @worker_shutdown.connect(weak=False)
            def _flush_otel_on_shutdown(**_: object) -> None:
                """Flush pending spans before a worker process exits (prefork child or main process)."""
                flush_telemetry()

            _flush_hook_registered = True

        _telemetry_initialized = True


@task_prerun.connect
def log_pool_status(task: "celery.Task", **_: object) -> None:  # type: ignore[name-defined]
    """Log DB connection pool state before each task to detect connection leaks.

    If checked_out equals pool size right when a task starts, connections
    are being held across tasks (likely across LLM API calls) and leaking.
    """
    from sqlalchemy.pool import QueuePool

    from app.core.db import engine

    pool = engine.pool
    if isinstance(pool, QueuePool):
        logger.info(
            f"[pool] task={task.name} checked_out={pool.checkedout()} "
            f"size={pool.size()} overflow={pool.overflow()}"
        )


@task_postrun.connect
def log_pool_status_post(task: "celery.Task", **_: object) -> None:  # type: ignore[name-defined]
    """Log DB connection pool state after each task completes (success or failure).

    Compare with task_prerun log — if checked_out is the same or higher after
    the task, connections were not returned and are leaking.
    """
    from sqlalchemy.pool import QueuePool

    from app.core.db import engine

    pool = engine.pool
    if isinstance(pool, QueuePool):
        logger.info(
            f"[pool] POST task={task.name} checked_out={pool.checkedout()} "
            f"size={pool.size()} overflow={pool.overflow()}"
        )


@task_failure.connect
def log_pool_status_failure(
    task_id: str, exception: Exception, sender: "celery.Task", **_: object  # type: ignore[name-defined]
) -> None:
    """Log DB connection pool state on task failure.

    Failures are the most likely path for sessions to leak — exceptions can
    bypass session cleanup if not guarded by a context manager.
    """
    from sqlalchemy.pool import QueuePool

    from app.core.db import engine

    pool = engine.pool
    if isinstance(pool, QueuePool):
        logger.warning(
            f"[pool] FAILED task={sender.name} task_id={task_id} "
            f"exc={type(exception).__name__} "
            f"checked_out={pool.checkedout()} "
            f"size={pool.size()} overflow={pool.overflow()}"
        )


@worker_process_init.connect
def initialize_worker_process(**_) -> None:
    """Initialize each forked Celery worker process.

    - Initialize Sentry so task transactions, errors, and logs ship to Sentry.
    - Set up OpenTelemetry so Celery tasks emit spans bridged into Sentry.
    """
    _initialize_worker_observability()


@worker_init.connect
def initialize_worker(**_) -> None:
    """Runs in the main process before the pool forks."""
    _initialize_worker_observability()

    # Children inherit this import; per-child cold imports caused SIGKILL loops (#1356)
    import app.services.assessment.duplicate_detection.service  # noqa: F401
    import app.services.llm.jobs  # noqa: F401


# Create Celery instance
celery_app = Celery(
    "ai_platform",
    broker=settings.RABBITMQ_URL,
    backend=settings.REDIS_URL,
    include=[
        "app.celery.tasks.job_execution",
    ],
)

# Define exchanges and queues with priority
DEFAULT_QUEUE = "default"
EVALUATIONS_QUEUE = "evaluations"
# Its own queue, so its backlog drives its own worker service's scaling and a burst cannot delay default tasks.
DEDUP_QUEUE = "dedup"
# Real-time RESPONSE assessments; a worker dedicated to it keeps them from waiting behind default work.
ASSESSMENT_RESPONSE_QUEUE = "assessment_response"

default_exchange = Exchange("default", type="direct")

# Celery configuration using environment variables
celery_app.conf.update(
    # Queue configuration with priority support
    task_queues=(
        Queue(
            DEFAULT_QUEUE,
            exchange=default_exchange,
            routing_key=DEFAULT_QUEUE,
            queue_arguments={"x-max-priority": 10},
        ),
        # Routing key must differ per queue on the shared direct exchange, or
        # messages fan out to both.
        Queue(
            EVALUATIONS_QUEUE,
            exchange=default_exchange,
            routing_key=EVALUATIONS_QUEUE,
            queue_arguments={"x-max-priority": 10},
        ),
        Queue(
            DEDUP_QUEUE,
            exchange=default_exchange,
            routing_key=DEDUP_QUEUE,
            queue_arguments={"x-max-priority": 10},
        ),
        Queue(
            ASSESSMENT_RESPONSE_QUEUE,
            exchange=default_exchange,
            routing_key=ASSESSMENT_RESPONSE_QUEUE,
            queue_arguments={"x-max-priority": 10},
        ),
    ),
    task_default_queue=DEFAULT_QUEUE,
    # Enable priority support
    task_inherit_parent_priority=True,
    worker_prefetch_multiplier=settings.CELERY_WORKER_PREFETCH_MULTIPLIER,
    # Worker configuration from environment
    worker_concurrency=settings.COMPUTED_CELERY_WORKER_CONCURRENCY,
    worker_max_tasks_per_child=settings.CELERY_WORKER_MAX_TASKS_PER_CHILD,
    worker_max_memory_per_child=settings.CELERY_WORKER_MAX_MEMORY_PER_CHILD,
    worker_proc_alive_timeout=settings.CELERY_WORKER_PROC_ALIVE_TIMEOUT,
    # Security
    worker_hijack_root_logger=False,
    worker_log_color=False,
    # Task execution from environment
    task_soft_time_limit=settings.CELERY_TASK_SOFT_TIME_LIMIT,
    task_time_limit=settings.CELERY_TASK_TIME_LIMIT,
    task_reject_on_worker_lost=True,
    task_ignore_result=False,
    task_acks_late=True,
    # Retry configuration from environment
    task_default_retry_delay=settings.CELERY_TASK_DEFAULT_RETRY_DELAY,
    task_max_retries=settings.CELERY_TASK_MAX_RETRIES,
    # Task configuration from environment
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone=settings.CELERY_TIMEZONE,
    enable_utc=settings.CELERY_ENABLE_UTC,
    task_track_started=True,
    task_always_eager=False,
    # Result backend settings from environment
    result_expires=settings.CELERY_RESULT_EXPIRES,
    result_compression="gzip",
    # Monitoring
    worker_send_task_events=True,
    task_send_sent_event=True,
    # Connection settings from environment
    broker_connection_retry_on_startup=True,
    broker_pool_limit=settings.CELERY_BROKER_POOL_LIMIT,
)
