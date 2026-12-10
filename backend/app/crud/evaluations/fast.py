"""Fast evaluation orchestration (run_mode="fast").

Synchronous text-eval path: makes Responses + Embeddings calls in parallel from
a single Celery task and persists per-stage units to S3. Each stage is skipped
on retry if its `batch_job` row already exists.

    Stage 1 — Responses unit:   evaluation_run.batch_job_id
    Stage 2 — Embeddings unit:  evaluation_run.embedding_batch_job_id
    Stage 3 — Score + trace + cost + latency (no marker; each step is idempotent)
    Stage 4 — Persist score unit (summary + per-trace) via the shared save_score
              helper, so the cached trace unit (score_trace_url) exists before
              the run is advertised as complete and the read path (trace view /
              resync / grouped export) mirrors the batch path.
    Stage 5 — Mark completed
    Stage 6 — Best-effort tail: drop the chunk artifacts, sync Langfuse scores.

Stage 4 precedes stage 5 deliberately: for a judged (v2) run the score unit is
the *only* copy of the per-row judge scores — nothing is written to Langfuse to
fall back on — so a crash between the two must leave the run `processing`, never
`completed` with its scores gone.

This module owns orchestration and IO. The per-item shapes live in
`fast_results`, the `batch_job` bookkeeping in `fast_chunks`, trace records in
`fast_traces`, and the two mutually exclusive scoring paths in `fast_cosine`
(v1) and `judge_stage` (v2).

See `Fast Evaluation SRD.md` for the full design.
"""

import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import openai
from langfuse import Langfuse
from openai import OpenAI
from sqlalchemy.orm.attributes import set_committed_value
from sqlmodel import Session

from app.core.cloud.storage import get_cloud_storage
from app.core.config import settings
from app.core.storage_utils import (
    load_json_from_object_store,
    upload_jsonl_to_object_store,
)
from app.crud.evaluations.core import (
    build_log_prefix,
    resolve_model_from_config,
    save_score,
    update_evaluation_run,
)
from app.crud.evaluations.cost import attach_cost
from app.crud.evaluations.dataset import (
    DATASET_META_DUPLICATION_FACTOR,
    get_dataset_by_id,
)
from app.crud.evaluations.embeddings import EMBEDDING_MODEL
from app.crud.evaluations.fast_chunks import (
    CHUNK_CONFIG_INDEX,
    CHUNK_CONFIG_RUN_ID,
    EMBEDDINGS_ENDPOINT,
    JOB_TYPE_EMBEDDING_FAST,
    JOB_TYPE_EVALUATION_FAST,
    JOB_TYPE_EVALUATION_FAST_CHUNK,
    RESPONSES_ENDPOINT,
    delete_response_chunk_artifacts,
    get_chunk_job,
    list_response_chunk_jobs,
)
from app.crud.evaluations.fast_cosine import (
    build_item_refs,
    classify_empty_side,
    score_cosine_run,
)
from app.crud.evaluations.fast_results import (
    EMBEDDING_USAGE_KEYS,
    GUARDRAIL_APPLIED,
    GUARDRAIL_METADATA_KEYS,
    INPUT_GUARDRAIL_METADATA_KEY,
    OUTPUT_GUARDRAIL_METADATA_KEY,
    RESPONSE_USAGE_KEYS,
    EmbeddingResult,
    ResponseResult,
    build_embedding_failure,
    build_response_result,
    extract_usage,
    is_failure_threshold_breached,
    is_guardrail_blocked,
    parse_embedding_pair,
    sum_usage,
)
from app.crud.evaluations.fast_traces import build_trace_records
from app.crud.evaluations.judge import METRIC_REGISTRY, JudgeMetricSpec, JudgeResult
from app.crud.evaluations.judge_stage import (
    build_metric_summary_scores,
    judge_rows,
    resolve_config_prompt,
    select_judgeable_rows,
)
from app.crud.evaluations.latency import attach_latency, elapsed_ms, start_timer
from app.crud.evaluations.langfuse import (
    create_langfuse_dataset_run,
    update_traces_with_cosine_scores,
)
from app.crud.evaluations.response_parsing import (
    extract_file_search_chunks,
    field_value,
)
from app.crud.evaluations.retry import (
    RETRY_WAVE_DELAYS_SECONDS,
    is_permanent_provider_error,
    retry_openai_call,
)
from app.crud.evaluations.score import (
    JUDGE_FAILED_REASON,
    EvaluationScore,
    OverallSummary,
    SummaryScore,
    compute_overall_summary,
)
from app.models.evaluation import TraceData
from app.crud.evaluations.summary import generate_run_ai_summary
from app.crud.job import create_batch_job, get_batch_job
from app.models import EvaluationRun, EvaluationRunUpdate
from app.models.batch_job import BatchJob, BatchJobCreate
from app.models.llm.request import (
    ConfigBlob,
    LLMCallConfig,
    QueryParams,
    TextContent,
    TextInput,
)
from app.models.llm.response import TextOutput
from app.services.llm.chain.types import BlockResult, GuardrailOutcomeEnum
from app.services.llm.jobs import execute_llm_call

logger = logging.getLogger(__name__)

_retry_openai_call = retry_openai_call(logger)


@_retry_openai_call
def _create_embedding(
    openai_client: OpenAI, *, model: str, output_text: str, ground_truth: str
) -> Any:
    return openai_client.embeddings.create(
        model=model, input=[output_text, ground_truth], encoding_format="float"
    )


def _run_in_pool(
    *,
    items: list[Any],
    worker: Callable[[Any], dict[str, Any]],
    max_workers: int,
) -> list[dict[str, Any]]:
    """Fan `worker` out over `items` in a thread pool; results keep `items` order."""
    workers = max(1, min(max_workers, len(items) or 1))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(worker, item) for item in items]
        return [future.result() for future in futures]


def _rerun_failed_rows(
    *,
    items: list[dict[str, Any]],
    results: list[dict[str, Any]],
    worker: Callable[[Any], dict[str, Any]],
    chunk_started: float,
) -> list[dict[str, Any]]:
    """Re-run retryable failed rows after each wave delay, until none are left.

    Waits are shared by the whole chunk, so a provider outage of a few minutes is
    waited out without per-row sleeps. Rows failing every wave keep their last result.
    """
    deadline = chunk_started + settings.EVAL_FAST_CHUNK_TIME_LIMIT_SECONDS
    # Called right after the first pass, so this is that pass's duration.
    last_pass_seconds = time.monotonic() - chunk_started
    for wave, delay in enumerate(RETRY_WAVE_DELAYS_SECONDS, start=1):
        pending = [
            i for i, r in enumerate(results) if r.get("failed") and r.get("retryable")
        ]
        if not pending:
            break
        # Hitting the task time limit would discard every row, so keep what we have.
        if time.monotonic() + delay + last_pass_seconds > deadline:
            logger.warning(
                f"[_rerun_failed_rows] Skipping remaining waves, not enough time left | "
                f"wave={wave} | delay_s={delay} | rows={len(pending)}"
            )
            break
        logger.info(
            f"[_rerun_failed_rows] Waiting before re-run | wave={wave} | "
            f"delay_s={delay} | rows={len(pending)}"
        )
        time.sleep(delay)
        pass_started = time.monotonic()
        rerun = _run_in_pool(
            items=[items[i] for i in pending],
            worker=worker,
            max_workers=settings.EVAL_FAST_API_CONCURRENCY,
        )
        last_pass_seconds = time.monotonic() - pass_started
        for i, result in zip(pending, rerun, strict=True):
            results[i] = result
    return results


def _execute_llm_call_for_question(
    *,
    config: LLMCallConfig,
    question: str,
    project_id: int,
    organization_id: int,
) -> BlockResult:
    """Generate one answer through the same `/llm/call` path production runs."""
    return execute_llm_call(
        config=config,
        # Fresh query per attempt: execute_llm_call mutates it in place.
        query=QueryParams(input=TextInput(content=TextContent(value=question))),
        job_id=uuid4(),
        project_id=project_id,
        organization_id=organization_id,
        request_metadata=None,
        langfuse_credentials=None,
        # Raw response carries the file_search hits the knowledge_base metric scores.
        include_provider_raw_response=True,
        include_guardrail_metadata=True,
        record_call=False,
    )


def _response_text(result: BlockResult) -> str:
    """Generated text; empty when blocked or output wasn't text."""
    output = result.response.response.output if result.response else None
    return output.content.value if isinstance(output, TextOutput) else ""


def _guardrail_fields(result: BlockResult) -> tuple[str | None, str | None, str | None]:
    """`(guardrail, input_to_llm, output_from_llm)` for a scored row."""
    # Rephrased rows never reached the LLM; blocked rows carry no metadata.
    if result.guardrail_outcome == GuardrailOutcomeEnum.BLOCKED:
        return f"{GuardrailOutcomeEnum.BLOCKED}: {result.error}", None, None
    if result.guardrail_outcome == GuardrailOutcomeEnum.REPHRASED:
        return GuardrailOutcomeEnum.REPHRASED, None, None

    metadata = result.metadata or {}
    guardrail = GUARDRAIL_APPLIED if metadata.keys() & GUARDRAIL_METADATA_KEYS else None
    return (
        guardrail,
        (metadata.get(INPUT_GUARDRAIL_METADATA_KEY) or {}).get("input_to_llm"),
        (metadata.get(OUTPUT_GUARDRAIL_METADATA_KEY) or {}).get("output_from_llm"),
    )


def _llm_call_for_item(
    *,
    config: LLMCallConfig,
    project_id: int,
    organization_id: int,
    item: dict[str, Any],
) -> ResponseResult:
    """Generate one item's answer. Never raises: that would abort the whole chunk."""
    item_id = item["id"]
    question = item["input"].get("question", "") if item.get("input") else ""
    ground_truth = (
        item["expected_output"].get("answer", "") if item.get("expected_output") else ""
    )
    question_id = (item.get("metadata") or {}).get("question_id")

    def failed_result(generated_output: str, retryable: bool = False) -> ResponseResult:
        return build_response_result(
            item_id=item_id,
            question=question,
            ground_truth=ground_truth,
            question_id=question_id,
            generated_output=generated_output,
            failed=True,
            retryable=retryable,
        )

    if not question:
        return failed_result("ERROR: missing question in dataset item")

    try:
        started = start_timer()
        result = _execute_llm_call_for_question(
            config=config,
            question=question,
            project_id=project_id,
            organization_id=organization_id,
        )
        latency_ms = elapsed_ms(started)
    except Exception as exc:
        logger.warning(
            f"[_llm_call_for_item] Item failed | item_id={item_id} | error={exc}",
            exc_info=True,
        )
        return failed_result(f"ERROR: {exc}")

    # A guardrail block also carries an error, but is a scored outcome, not a failure.
    if (
        result.error is not None
        and result.guardrail_outcome != GuardrailOutcomeEnum.BLOCKED
    ):
        logger.warning(
            f"[_llm_call_for_item] Item failed | item_id={item_id} | "
            f"error={result.error}"
        )
        return failed_result(
            f"ERROR: {result.error}",
            retryable=result.retryable
            and not is_permanent_provider_error(result.error),
        )

    guardrail, input_to_llm, output_from_llm = _guardrail_fields(result)
    if result.guardrail_outcome is not None:
        latency_ms = None

    # Tokens are billed even on an output block, so usage is read off every outcome.
    return build_response_result(
        item_id=item_id,
        question=question,
        ground_truth=ground_truth,
        question_id=question_id,
        # Empty for a blocked row: it has no response.
        generated_output=_response_text(result),
        response_id=(
            result.response.response.provider_response_id if result.response else None
        ),
        usage=extract_usage(result.usage, RESPONSE_USAGE_KEYS),
        failed=False,
        guardrail=guardrail,
        input_to_llm=input_to_llm,
        output_from_llm=output_from_llm,
        retrieved_chunks=extract_file_search_chunks(
            result.response.provider_raw_response if result.response else None
        ),
        latency_ms=latency_ms,
    )


def _embedding_call_for_pair(
    *,
    openai_client: OpenAI,
    embedding_model: str,
    item_id: str,
    output_text: str,
    ground_truth: str,
) -> EmbeddingResult:
    """Embed an (output, ground_truth) pair; `failed=True` on a terminal failure."""
    if not output_text or not ground_truth:
        return build_embedding_failure(item_id, "empty output or ground_truth")

    try:
        started = start_timer()
        response = _create_embedding(
            openai_client,
            model=embedding_model,
            output_text=output_text,
            ground_truth=ground_truth,
        )
        latency_ms = elapsed_ms(started)
    except openai.OpenAIError as exc:
        logger.warning(
            f"[_embedding_call_for_pair] Item failed | item_id={item_id} | error={exc}"
        )
        return build_embedding_failure(item_id, str(exc))

    return parse_embedding_pair(
        item_id=item_id, response=response, latency_ms=latency_ms
    )


def _upload_unit_to_s3(
    *,
    session: Session,
    project_id: int,
    eval_run_id: int,
    filename: str,
    results: list[dict[str, Any]],
) -> str | None:
    """Upload a stage unit (responses or embeddings) as JSON to S3."""
    storage = get_cloud_storage(session=session, project_id=project_id)
    return upload_jsonl_to_object_store(
        storage=storage,
        results=results,
        filename=filename,
        subdirectory=f"evaluations/fast/{eval_run_id}",
        format="json",
    )


def _load_unit_from_s3(
    *, session: Session, project_id: int, url: str
) -> list[dict[str, Any]]:
    """Load a stage unit back from S3. Raises if the unit cannot be loaded."""
    storage = get_cloud_storage(session=session, project_id=project_id)
    data = load_json_from_object_store(storage=storage, url=url)
    if data is None:
        raise RuntimeError(f"Failed to load fast eval unit from S3 | url={url}")
    if not isinstance(data, list):
        raise RuntimeError(
            f"Fast eval unit at {url} is not a list | type={type(data).__name__}"
        )
    return data


def _load_completed_stage(
    *,
    session: Session,
    batch_job_id: int | None,
    project_id: int,
) -> list[dict[str, Any]] | None:
    """Return a stage's persisted unit if its batch_job already completed, else None.

    This is the per-stage retry skip: a `batch_job` row with a `raw_output_url`
    means the stage finished on an earlier attempt, so we reload from S3 instead
    of re-calling OpenAI.
    """
    if not batch_job_id:
        return None
    existing = get_batch_job(session=session, batch_job_id=batch_job_id)
    if not (existing and existing.raw_output_url):
        return None
    return _load_unit_from_s3(
        session=session, project_id=project_id, url=existing.raw_output_url
    )


def _cleanup_response_chunks(*, session: Session, eval_run: EvaluationRun) -> None:
    """Drop the per-chunk S3 files + batch_job rows once a run completes.

    Best-effort end to end: this runs after the completed transition, so anything
    raising here would flip an already-completed run to failed over orphaned
    chunk files nobody reads. Resolving storage is guarded for the same reason
    the deletes are.
    """
    try:
        storage = get_cloud_storage(session=session, project_id=eval_run.project_id)
    except Exception as exc:
        logger.warning(
            f"[_cleanup_response_chunks] Cleanup skipped (orphans harmless) | "
            f"eval_run_id={eval_run.id} | error={exc}",
            exc_info=True,
        )
        return

    delete_response_chunk_artifacts(
        session=session, storage=storage, eval_run_id=eval_run.id
    )


def run_response_chunk(
    *,
    session: Session,
    eval_run: EvaluationRun,
    config_blob: ConfigBlob,
    dataset_items_slice: list[dict[str, Any]],
    chunk_index: int,
) -> None:
    """Run the responses stage over one slice of dataset items.

    Idempotent: skipped when this (eval_run, chunk_index) already has a
    raw_output_url, so redelivery or a cron re-enqueue never re-charges OpenAI.
    The failure threshold is not checked here — it's decided over the merged set
    at aggregation.

    Concurrency: two workers racing the same chunk_index can both pass the skip
    guard and write two rows; the merge de-duplicates per index.
    """
    existing = get_chunk_job(
        session=session, eval_run_id=eval_run.id, chunk_index=chunk_index
    )
    if existing and existing.raw_output_url:
        return

    # Resolved blob passed ad-hoc skips a per-row config fetch; shared read-only.
    config = LLMCallConfig(blob=config_blob)
    # Read off the session-bound row here: the workers must not touch it in threads.
    project_id = eval_run.project_id
    organization_id = eval_run.organization_id

    # Native params are a dict, Kaapi params a typed model; field_value reads either.
    model = field_value(config_blob.completion.params, "model")

    def worker(item: dict[str, Any]) -> dict[str, Any]:
        return _llm_call_for_item(
            config=config,
            project_id=project_id,
            organization_id=organization_id,
            item=item,
        )

    chunk_started = time.monotonic()
    results = _run_in_pool(
        items=dataset_items_slice,
        worker=worker,
        max_workers=settings.EVAL_FAST_API_CONCURRENCY,
    )
    results = _rerun_failed_rows(
        items=dataset_items_slice,
        results=results,
        worker=worker,
        chunk_started=chunk_started,
    )

    raw_output_url = _upload_unit_to_s3(
        session=session,
        project_id=eval_run.project_id,
        eval_run_id=eval_run.id,
        filename=f"responses_{eval_run.id}_{chunk_index}.json",
        results=results,
    )
    create_batch_job(
        session=session,
        batch_job_create=BatchJobCreate(
            provider="openai",
            job_type=JOB_TYPE_EVALUATION_FAST_CHUNK,
            config={
                "run_mode": "fast",
                "endpoint": RESPONSES_ENDPOINT,
                "model": model,
                "usage": sum_usage(results, RESPONSE_USAGE_KEYS),
                CHUNK_CONFIG_RUN_ID: eval_run.id,
                CHUNK_CONFIG_INDEX: chunk_index,
            },
            raw_output_url=raw_output_url,
            total_items=len(results),
            organization_id=eval_run.organization_id,
            project_id=eval_run.project_id,
        ),
    )


def _merge_response_chunks(
    *,
    session: Session,
    eval_run: EvaluationRun,
) -> tuple[EvaluationRun, list[ResponseResult]]:
    """Concatenate every response chunk into the canonical responses unit.

    Skipped on retry when `eval_run.batch_job_id` is set (canonical unit
    reloaded from S3) so aggregate redelivery never re-merges. Chunks are
    ordered by index and de-duplicated per index — a healer re-enqueue may race
    a slow chunk — so the merged order, and the scores, stay reproducible.
    """
    cached = _load_completed_stage(
        session=session,
        batch_job_id=eval_run.batch_job_id,
        project_id=eval_run.project_id,
    )
    if cached is not None:
        return eval_run, cached

    chunk_job_by_index: dict[int, BatchJob] = {}
    for job in list_response_chunk_jobs(session=session, eval_run_id=eval_run.id):
        chunk_index = int(job.config.get(CHUNK_CONFIG_INDEX, -1))
        if job.raw_output_url and chunk_index not in chunk_job_by_index:
            chunk_job_by_index[chunk_index] = job

    results: list[dict[str, Any]] = []
    for chunk_index in sorted(chunk_job_by_index):
        raw_output_url = chunk_job_by_index[chunk_index].raw_output_url
        assert raw_output_url is not None  # guaranteed by the filter above
        results.extend(
            _load_unit_from_s3(
                session=session, project_id=eval_run.project_id, url=raw_output_url
            )
        )

    raw_output_url = _upload_unit_to_s3(
        session=session,
        project_id=eval_run.project_id,
        eval_run_id=eval_run.id,
        filename=f"responses_{eval_run.id}.json",
        results=results,
    )
    model = (
        next(iter(chunk_job_by_index.values())).config.get("model")
        if chunk_job_by_index
        else None
    )
    batch_job = create_batch_job(
        session=session,
        batch_job_create=BatchJobCreate(
            provider="openai",
            job_type=JOB_TYPE_EVALUATION_FAST,
            config={
                "run_mode": "fast",
                "endpoint": RESPONSES_ENDPOINT,
                "model": model,
                "usage": sum_usage(results, RESPONSE_USAGE_KEYS),
            },
            raw_output_url=raw_output_url,
            total_items=len(results),
            organization_id=eval_run.organization_id,
            project_id=eval_run.project_id,
        ),
    )

    # batch_job_id / total_items aren't on EvaluationRunUpdate; set them directly.
    eval_run.batch_job_id = batch_job.id
    eval_run.total_items = len(results)
    eval_run = update_evaluation_run(
        session=session, eval_run=eval_run, update=EvaluationRunUpdate()
    )
    return eval_run, results


def _stage2_embeddings(
    *,
    session: Session,
    openai_client: OpenAI,
    eval_run: EvaluationRun,
    response_results: list[ResponseResult],
) -> tuple[EvaluationRun, list[EmbeddingResult]]:
    """Stage 2 — embed each (output, ground_truth) pair; skipped on retry if done."""
    cached = _load_completed_stage(
        session=session,
        batch_job_id=eval_run.embedding_batch_job_id,
        project_id=eval_run.project_id,
    )
    if cached is not None:
        return eval_run, cached

    # Blocked rows are unscoreable, not failed; embedding them trips the threshold.
    embed_candidates = [
        r
        for r in response_results
        if not r.get("failed") and not is_guardrail_blocked(r)
    ]

    embedding_results = _run_in_pool(
        items=embed_candidates,
        worker=lambda result: _embedding_call_for_pair(
            openai_client=openai_client,
            embedding_model=EMBEDDING_MODEL,
            item_id=result["item_id"],
            output_text=result.get("generated_output", ""),
            ground_truth=result.get("ground_truth", ""),
        ),
        max_workers=settings.EVAL_FAST_API_CONCURRENCY,
    )

    failed_count = sum(1 for r in embedding_results if r.get("failed"))
    # Threshold is over the whole dataset: Stage 1 failures count as failures too.
    total_failures = failed_count + sum(1 for r in response_results if r.get("failed"))

    if is_failure_threshold_breached(
        failed_rows=total_failures, total_rows=len(response_results)
    ):
        raise RuntimeError(
            f"Fast eval Stage 2 exceeded failure threshold | "
            f"failed={total_failures}/{len(response_results)} | "
            f"threshold={settings.EVAL_FAST_FAILURE_THRESHOLD}"
        )

    raw_output_url = _upload_unit_to_s3(
        session=session,
        project_id=eval_run.project_id,
        eval_run_id=eval_run.id,
        filename=f"embeddings_{eval_run.id}.json",
        results=embedding_results,
    )
    batch_job = create_batch_job(
        session=session,
        batch_job_create=BatchJobCreate(
            provider="openai",
            job_type=JOB_TYPE_EMBEDDING_FAST,
            config={
                "run_mode": "fast",
                "endpoint": EMBEDDINGS_ENDPOINT,
                "embedding_model": EMBEDDING_MODEL,
                "usage": sum_usage(embedding_results, EMBEDDING_USAGE_KEYS),
            },
            raw_output_url=raw_output_url,
            total_items=len(embedding_results),
            organization_id=eval_run.organization_id,
            project_id=eval_run.project_id,
        ),
    )
    eval_run = update_evaluation_run(
        session=session,
        eval_run=eval_run,
        update=EvaluationRunUpdate(embedding_batch_job_id=batch_job.id),
    )
    return eval_run, embedding_results


@dataclass
class _ScoringOutcome:
    """What one scoring path (cosine or judge) contributes to Stage 3."""

    summary_scores: list[SummaryScore] = field(default_factory=list)
    unscoreable: dict[str, str] = field(default_factory=dict)
    write_items: list[dict[str, Any]] = field(default_factory=list)
    cosine_by_item_id: dict[str, float] = field(default_factory=dict)
    judge_results: dict[str, JudgeResult] = field(default_factory=dict)
    metrics: list[JudgeMetricSpec] = field(default_factory=list)
    config_prompt: str = ""


def _attach_stage_costs(
    *,
    session: Session,
    eval_run: EvaluationRun,
    log_prefix: str,
    model: str | None,
    response_results: list[dict[str, Any]],
    embedding_results: list[dict[str, Any]] | None,
) -> None:
    """Attach the response- and embedding-stage costs and latency (idempotent per stage)."""
    if response_results:
        attach_cost(
            session=session,
            eval_run=eval_run,
            log_prefix=log_prefix,
            response_model=model,
            response_results=response_results,
        )

    # attach_cost expects the raw OpenAI batch shape; rebuild it from embedding_results.
    embedding_raw = [
        {
            "response": {
                "body": {
                    "usage": r.get("usage") or dict.fromkeys(EMBEDDING_USAGE_KEYS, 0)
                }
            }
        }
        for r in (embedding_results or [])
        if not r.get("failed")
    ]
    if embedding_raw:
        attach_cost(
            session=session,
            eval_run=eval_run,
            log_prefix=log_prefix,
            embedding_model=EMBEDDING_MODEL,
            embedding_raw_results=embedding_raw,
        )

    attach_latency(
        eval_run=eval_run,
        log_prefix=log_prefix,
        response_results=response_results or None,
        embedding_results=embedding_results or None,
    )


def _score_cosine_path(
    *,
    response_results: list[ResponseResult],
    embedding_results: list[EmbeddingResult] | None,
    item_refs: dict[str, str],
    trace_id_mapping: dict[str, str],
    eval_run: EvaluationRun,
) -> _ScoringOutcome:
    """v1 — cosine over the embedded pairs, plus the Langfuse write list."""
    cosine = score_cosine_run(
        response_results=response_results,
        embedding_results=embedding_results,
        item_refs=item_refs,
        trace_id_mapping=trace_id_mapping,
        total_items=eval_run.total_items,
    )
    # Durable source of truth, keyed by ref, persisted by the Stage 3 commit.
    eval_run.per_item_scores = cosine.per_item_scores
    return _ScoringOutcome(
        summary_scores=cosine.summary_scores,
        unscoreable=cosine.unscoreable,
        write_items=cosine.write_items,
        cosine_by_item_id=cosine.item_id_to_score,
    )


def _score_judge_path(
    *,
    session: Session,
    openai_client: OpenAI,
    response_results: list[ResponseResult],
    item_refs: dict[str, str],
    eval_run: EvaluationRun,
    log_prefix: str,
) -> _ScoringOutcome:
    """v2 — one combined judge call per row; no cosine, no Langfuse writes."""
    outcome = _ScoringOutcome(metrics=list(METRIC_REGISTRY.values()))

    # A row is judgeable only with a non-empty generated AND golden answer.
    for response in response_results:
        reason = classify_empty_side(response)
        if reason is not None:
            outcome.unscoreable[item_refs[response["item_id"]]] = reason

    # Run-level input; None means prompt metric drops per row, run still completes.
    outcome.config_prompt = (
        resolve_config_prompt(session=session, eval_run=eval_run) or ""
    )

    outcome.judge_results, judge_failed_refs, judge_model = judge_rows(
        session=session,
        openai_client=openai_client,
        metrics=outcome.metrics,
        config_prompt=outcome.config_prompt,
        judgeable=select_judgeable_rows(response_results),
        item_refs=item_refs,
        log_prefix=log_prefix,
    )

    # setdefault so a row already flagged empty_output/empty_ground_truth keeps it.
    for ref in judge_failed_refs:
        outcome.unscoreable.setdefault(ref, JUDGE_FAILED_REASON)

    outcome.summary_scores = build_metric_summary_scores(
        metrics=outcome.metrics, judge_results=outcome.judge_results
    )

    # One combined judge call means all metric tokens land in single cost stage.
    if outcome.judge_results and judge_model:
        judge_usage_rows: list[dict[str, Any]] = []
        for result in outcome.judge_results.values():
            judge_usage_rows.append(
                {"usage": result.usage, "latency_ms": result.latency_ms}
            )
        attach_cost(
            session=session,
            eval_run=eval_run,
            log_prefix=log_prefix,
            judge_model=judge_model,
            judge_results=judge_usage_rows,
        )
        attach_latency(
            eval_run=eval_run,
            log_prefix=log_prefix,
            judge_results=judge_usage_rows,
        )
    return outcome


def _effective_duplication_factor(*, session: Session, eval_run: EvaluationRun) -> int:
    """The run's duplication factor, falling back to the dataset's stored one.

    Falls back to 1 (no repetition) when neither resolves, so the summary still
    generates.
    """
    if eval_run.duplication_factor is not None:
        return max(1, eval_run.duplication_factor)

    dataset = get_dataset_by_id(
        session=session,
        dataset_id=eval_run.dataset_id,
        organization_id=eval_run.organization_id,
        project_id=eval_run.project_id,
    )
    metadata = dataset.dataset_metadata if dataset else None
    return max(1, int((metadata or {}).get(DATASET_META_DUPLICATION_FACTOR, 1)))


def _build_overall_summary(
    *,
    session: Session,
    eval_run: EvaluationRun,
    outcome: _ScoringOutcome,
    traces: list[TraceData],
) -> OverallSummary | None:
    """Run-level weighted rollup, plus the best-effort AI note diagnosing the traces."""
    avg_by_name = {s["name"]: s["avg"] for s in outcome.summary_scores if "avg" in s}
    overall = compute_overall_summary(
        metric_avgs={
            spec.key.value: avg_by_name[spec.score_name]
            for spec in outcome.metrics
            if spec.score_name in avg_by_name
        },
        metric_weights={spec.key.value: spec.weight for spec in outcome.metrics},
        metric_names={spec.key.value: spec.score_name for spec in outcome.metrics},
    )
    if overall is None:
        return None

    overall["ai_summary"] = generate_run_ai_summary(
        model=settings.EVAL_SUMMARY_MODEL,
        run_name=eval_run.run_name,
        duplication_factor=_effective_duplication_factor(
            session=session, eval_run=eval_run
        ),
        config_prompt=outcome.config_prompt,
        traces=traces,
    )
    return overall


def _stage3_score_and_trace(
    *,
    session: Session,
    openai_client: OpenAI,
    eval_run: EvaluationRun,
    langfuse: Langfuse | None,
    response_results: list[ResponseResult],
    embedding_results: list[EmbeddingResult] | None,
    log_prefix: str,
) -> tuple[EvaluationRun, EvaluationScore, list[dict[str, Any]]]:
    """Stage 3 — cosine (v1) or judge (v2), create traces, attach costs + latency. Idempotent.

    Returns the run, the full score unit (summary_scores + per-trace records in the
    batch path's shape), and the Langfuse `write_items` (empty for v2). Everything
    is keyed by `ref` (trace_id when traced, else item_id) so it works without
    Langfuse.

    The two scoring paths are mutually exclusive, gated on `eval_run.is_judge_run`:
      - v1: cosine over the embedded pairs, per_item_scores, the Cosine summary
        score and Langfuse sync — unchanged; v1 never judges, so a judge failure
        can never block a cosine score.
      - v2: no embeddings ran, so cosine is skipped entirely; one combined judge
        call scores every enabled metric per row, per_item_scores stays NULL, and
        nothing is written to Langfuse.
    """
    is_judge_run = eval_run.is_judge_run

    model = resolve_model_from_config(session=session, eval_run=eval_run)
    trace_id_mapping = create_langfuse_dataset_run(
        langfuse=langfuse,
        dataset_name=eval_run.dataset_name,
        run_name=eval_run.run_name,
        results=response_results,
        model=model,
    )
    item_refs = build_item_refs(response_results, trace_id_mapping)

    def attach_costs() -> None:
        _attach_stage_costs(
            session=session,
            eval_run=eval_run,
            log_prefix=log_prefix,
            model=model,
            response_results=response_results,
            embedding_results=embedding_results,
        )

    if is_judge_run:
        # Response cost lands before the judge's own cost stage.
        attach_costs()
        outcome = _score_judge_path(
            session=session,
            openai_client=openai_client,
            response_results=response_results,
            item_refs=item_refs,
            eval_run=eval_run,
            log_prefix=log_prefix,
        )
    else:
        outcome = _score_cosine_path(
            response_results=response_results,
            embedding_results=embedding_results,
            item_refs=item_refs,
            trace_id_mapping=trace_id_mapping,
            eval_run=eval_run,
        )
        attach_costs()

    eval_run.unscoreable = outcome.unscoreable or None

    traces = build_trace_records(
        response_results=response_results,
        item_refs=item_refs,
        is_judge_run=is_judge_run,
        judge_results=outcome.judge_results,
        metrics=outcome.metrics,
        cosine_by_item_id=outcome.cosine_by_item_id,
        unscoreable=outcome.unscoreable,
    )

    # Runs after the traces, since the AI summary diagnoses them.
    overall = (
        _build_overall_summary(
            session=session, eval_run=eval_run, outcome=outcome, traces=traces
        )
        if is_judge_run
        else None
    )

    # Persist cost + latency + unscoreable here; the score unit (summary + traces) is persisted
    # by the caller via save_score, before the completed transition, so it lands in
    # S3 like the batch path. This write must stay committed: save_score opens a
    # second session on the same row.
    eval_run = update_evaluation_run(
        session=session,
        eval_run=eval_run,
        update=EvaluationRunUpdate(
            cost=eval_run.cost,
            latency=eval_run.latency,
            unscoreable=eval_run.unscoreable,
        ),
    )

    score: EvaluationScore = {
        "summary_scores": outcome.summary_scores,
        "traces": traces,
    }
    if overall is not None:
        score["overall"] = overall
    return eval_run, score, outcome.write_items


def _sync_scores_to_langfuse(
    *, langfuse: Langfuse | None, write_items: list[dict[str, Any]], log_prefix: str
) -> bool:
    """Write cosine scores back to Langfuse; False if any write was lost.

    Never fails the run — the score already lives on `eval_run`, so a cron can
    retry the gap from the durable per_item_scores map.
    """
    if langfuse is None or not write_items:
        return True

    try:
        failed_trace_ids = update_traces_with_cosine_scores(
            langfuse=langfuse, per_item_scores=write_items
        )
    except Exception as exc:
        logger.warning(
            f"[_sync_scores_to_langfuse] {log_prefix} Failed to update Langfuse "
            f"traces with scores | error={exc}",
            exc_info=True,
        )
        return False

    if failed_trace_ids:
        logger.warning(
            f"[_sync_scores_to_langfuse] {log_prefix} {len(failed_trace_ids)} "
            f"Langfuse score writes failed; recoverable from durable "
            f"per_item_scores on resync"
        )
        return False
    return True


def run_fast_evaluation(
    *,
    session: Session,
    openai_client: OpenAI,
    langfuse: Langfuse | None,
    eval_run: EvaluationRun,
) -> EvaluationRun:
    """Merge the response chunks, then run embeddings + scoring + completion.

    Called from `run_evaluation_fast_aggregate` (the cron barrier enqueues it
    only after every chunk has a raw_output_url). Stages are skipped on retry
    when their batch_job marker is set. Raises on terminal failure (run marked
    failed).

    `langfuse` is None for v2 judged runs (fully Kaapi-native, no trace creation
    or score sync) and for tracing-opted-out projects; scoring falls back to
    keying by item_id. Whether the run judges is read from `eval_run.is_judge_run`.
    """
    log_prefix = build_log_prefix(eval_run)

    if eval_run.status == "pending":
        eval_run = update_evaluation_run(
            session=session,
            eval_run=eval_run,
            update=EvaluationRunUpdate(status="processing"),
        )

    # Stage 1 — merge the response chunks.
    eval_run, response_results = _merge_response_chunks(
        session=session, eval_run=eval_run
    )

    # Failure threshold is decided over the full merged set, not per chunk.
    failed_count = sum(1 for r in response_results if r.get("failed"))
    if is_failure_threshold_breached(
        failed_rows=failed_count, total_rows=len(response_results)
    ):
        raise RuntimeError(
            f"Fast eval exceeded failure threshold | "
            f"failed={failed_count}/{len(response_results)} | "
            f"threshold={settings.EVAL_FAST_FAILURE_THRESHOLD}"
        )

    # Stage 2 — embeddings feed only cosine, so v2 judged runs skip it entirely
    # (no embedding API calls, no embedding_batch_job). v1 embeds exactly as before.
    embedding_results: list[dict[str, Any]] | None = None
    if not eval_run.is_judge_run:
        eval_run, embedding_results = _stage2_embeddings(
            session=session,
            openai_client=openai_client,
            eval_run=eval_run,
            response_results=response_results,
        )

    # Stage 3
    eval_run, score, write_items = _stage3_score_and_trace(
        session=session,
        openai_client=openai_client,
        eval_run=eval_run,
        langfuse=langfuse,
        response_results=response_results,
        embedding_results=embedding_results,
        log_prefix=log_prefix,
    )

    # Stage 4 — persist the score unit (traces to S3, summary + overall to the DB)
    # BEFORE the run is advertised as complete. On v2 this unit is the only copy
    # of the per-row judge scores, so it has to be durable first: a crash here
    # leaves the run `processing` and visibly unfinished, never `completed` with
    # its scores gone. save_score opens its own Session on this row, so Stage 3's
    # write above must stay committed before this point or the two sessions
    # deadlock on the row lock.
    saved = save_score(
        eval_run_id=eval_run.id,
        organization_id=eval_run.organization_id,
        project_id=eval_run.project_id,
        score=score,
    )
    if saved is None:
        raise RuntimeError(
            f"Score unit not persisted; run row is gone | eval_run_id={eval_run.id}"
        )

    # Stage 5 — mark completed. Cost + latency were persisted in Stage 3, score in Stage 4,
    # so there's never a completed + NULL-score window.
    eval_run = update_evaluation_run(
        session=session,
        eval_run=eval_run,
        update=EvaluationRunUpdate(status="completed", cost=eval_run.cost),
    )

    # Stage 6 — best-effort tail, nothing here may fail a completed run.
    _cleanup_response_chunks(session=session, eval_run=eval_run)

    # Cosine scores go to Langfuse after completion (mirrors the batch path);
    # is_score_updated tracks the outcome so a cron can retry the gap.
    eval_run = update_evaluation_run(
        session=session,
        eval_run=eval_run,
        update=EvaluationRunUpdate(
            is_score_updated=_sync_scores_to_langfuse(
                langfuse=langfuse, write_items=write_items, log_prefix=log_prefix
            )
        ),
    )
    # Expose full score (traces live in S3) without flushing it into the row.
    set_committed_value(eval_run, "score", score)

    return eval_run
