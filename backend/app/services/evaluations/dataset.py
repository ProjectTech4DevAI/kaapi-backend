"""Dataset management service for evaluations."""

import logging

from fastapi import HTTPException
from sqlmodel import Session

from app.core.cloud import get_cloud_storage
from app.crud.evaluations import (
    create_evaluation_dataset,
    upload_csv_to_object_store,
)
from app.crud.evaluations.dataset import (
    DATASET_META_DUPLICATION_FACTOR,
    DATASET_META_ORIGINAL_ITEMS,
    DATASET_META_TOTAL_ITEMS,
)
from app.models.evaluation import EvaluationDataset
from app.services.evaluations.validators import (
    parse_csv_items,
    sanitize_dataset_name,
)

logger = logging.getLogger(__name__)


def upload_dataset(
    session: Session,
    csv_content: bytes,
    dataset_name: str,
    description: str | None,
    duplication_factor: int,
    organization_id: int,
    project_id: int,
) -> EvaluationDataset:
    """
    Orchestrate dataset upload workflow.

    Steps:
    1. Sanitize dataset name
    2. Parse and validate CSV
    3. Upload to object store
    4. Store metadata in database

    Args:
        session: Database session
        csv_content: Raw CSV file content
        dataset_name: Name for the dataset
        description: Optional dataset description
        duplication_factor: Number of times to duplicate each item
        organization_id: Organization ID
        project_id: Project ID

    Returns:
        Created EvaluationDataset record

    Raises:
        HTTPException: If upload fails at any step
    """
    # Step 1: Sanitize dataset name
    original_name = dataset_name
    try:
        dataset_name = sanitize_dataset_name(dataset_name)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=f"Invalid dataset name: {str(e)}")

    if original_name != dataset_name:
        logger.info(
            f"[upload_dataset] Dataset name sanitized | '{original_name}' -> '{dataset_name}'"
        )

    logger.info(
        f"[upload_dataset] Uploading dataset | dataset={dataset_name} | "
        f"duplication_factor={duplication_factor} | org_id={organization_id} | "
        f"project_id={project_id}"
    )

    # Step 2: Parse CSV and extract items
    original_items = parse_csv_items(csv_content)
    original_items_count = len(original_items)
    total_items_count = original_items_count * duplication_factor

    logger.info(
        f"[upload_dataset] Parsed items from CSV | original={original_items_count} | "
        f"total_with_duplication={total_items_count}"
    )

    # Step 3: Upload to object store. Mandatory: the CSV is the only copy of the
    # items, which are duplicated at run time rather than physically.
    try:
        storage = get_cloud_storage(session=session, project_id=project_id)
        object_store_url = upload_csv_to_object_store(
            storage=storage, csv_content=csv_content, dataset_name=dataset_name
        )
    except Exception as e:
        logger.error(
            f"[upload_dataset] Failed to upload CSV to object store | {e}",
            exc_info=True,
        )
        object_store_url = None

    if not object_store_url:
        raise HTTPException(
            status_code=500,
            detail="Failed to store dataset CSV in object store",
        )

    logger.info(
        f"[upload_dataset] Successfully uploaded CSV to object store | {object_store_url}"
    )

    # Step 4: Store metadata in database
    metadata = {
        DATASET_META_ORIGINAL_ITEMS: original_items_count,
        DATASET_META_TOTAL_ITEMS: total_items_count,
        DATASET_META_DUPLICATION_FACTOR: duplication_factor,
    }

    dataset = create_evaluation_dataset(
        session=session,
        name=dataset_name,
        description=description,
        dataset_metadata=metadata,
        object_store_url=object_store_url,
        organization_id=organization_id,
        project_id=project_id,
    )

    logger.info(
        f"[upload_dataset] Successfully created dataset record in database | "
        f"id={dataset.id} | name={dataset_name}"
    )

    return dataset
