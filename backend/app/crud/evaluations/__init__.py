"""Evaluation-related CRUD operations."""

from app.crud.evaluations.core import (
    create_evaluation_run,
    get_evaluation_run_by_id,
    list_evaluation_runs,
    resolve_evaluation_config,
    resolve_model_from_config,
    save_score,
)
from app.crud.evaluations.cron import (
    process_all_pending_evaluations,
    process_all_pending_evaluations_sync,
)
from app.crud.evaluations.dataset import (
    create_evaluation_dataset,
    delete_dataset,
    get_dataset_by_id,
    list_datasets,
    upload_csv_to_object_store,
)
from app.crud.evaluations.embeddings import calculate_cosine_similarity
from app.crud.evaluations.fast import run_fast_evaluation, run_response_chunk
from app.crud.evaluations.fast_chunks import (
    JOB_TYPE_EMBEDDING_FAST,
    JOB_TYPE_EVALUATION_FAST,
    JOB_TYPE_EVALUATION_FAST_CHUNK,
    list_response_chunk_jobs,
)
from app.crud.evaluations.iteration import (
    create_evaluation_iteration_run,
    get_evaluation_iteration_run_by_id,
    list_processing_evaluation_iteration_runs,
    update_evaluation_iteration_run,
)
from app.crud.evaluations.langfuse import (
    create_langfuse_dataset_run,
    fetch_dataset_items,
    fetch_trace_scores_from_langfuse,
    update_traces_with_cosine_scores,
)
from app.crud.evaluations.merge import (
    merge_scores_step_forward,
    sort_traces_by_question_id,
)
from app.crud.evaluations.score import (
    CategoricalSummaryScore,
    EvaluationScore,
    NumericSummaryScore,
    SummaryScore,
)
from app.models.evaluation import TraceData, TraceScore

__all__ = [
    # Core
    "create_evaluation_run",
    "get_evaluation_run_by_id",
    "list_evaluation_runs",
    "resolve_evaluation_config",
    "resolve_model_from_config",
    "save_score",
    # Cron
    "process_all_pending_evaluations",
    "process_all_pending_evaluations_sync",
    # Dataset
    "create_evaluation_dataset",
    "delete_dataset",
    "get_dataset_by_id",
    "list_datasets",
    "upload_csv_to_object_store",
    # Fast eval
    "JOB_TYPE_EMBEDDING_FAST",
    "JOB_TYPE_EVALUATION_FAST",
    "JOB_TYPE_EVALUATION_FAST_CHUNK",
    "list_response_chunk_jobs",
    "run_fast_evaluation",
    "run_response_chunk",
    # Iteration loop
    "create_evaluation_iteration_run",
    "get_evaluation_iteration_run_by_id",
    "list_processing_evaluation_iteration_runs",
    "update_evaluation_iteration_run",
    # Embeddings
    "calculate_cosine_similarity",
    # Langfuse
    "create_langfuse_dataset_run",
    "fetch_dataset_items",
    "fetch_trace_scores_from_langfuse",
    "update_traces_with_cosine_scores",
    # Merge (step-forward resync)
    "merge_scores_step_forward",
    "sort_traces_by_question_id",
    # Score types
    "CategoricalSummaryScore",
    "EvaluationScore",
    "NumericSummaryScore",
    "SummaryScore",
    "TraceData",
    "TraceScore",
]
