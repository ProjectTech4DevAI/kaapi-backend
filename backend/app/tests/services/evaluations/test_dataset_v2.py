"""Tests for the Langfuse-free dataset upload service (`upload_dataset`).

Covers the v2 upload slice of the three-metric SRD
(docs/srd-three-metric-evaluation-verdict.md, FR-19/FR-20):

- FR-19: creates the `evaluation_dataset` row with `langfuse_dataset_id` null.
- FR-20: stores only the original rows (no physical duplication) and records the
  original/total counts and stored duplication factor.

Object storage is the external boundary and is mocked; the dataset row lands in
the real (transactional) DB.
"""

from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException
from sqlmodel import Session

from app.crud.evaluations.dataset import (
    DATASET_META_DUPLICATION_FACTOR,
    DATASET_META_ORIGINAL_ITEMS,
    DATASET_META_TOTAL_ITEMS,
)
from app.models import EvaluationDataset
from app.services.evaluations.dataset import upload_dataset
from app.tests.utils.auth import TestAuthContext
from app.tests.utils.utils import random_lower_string

_DATASET = "app.services.evaluations.dataset"

_CSV = b"question,answer\nQ0?,A0\nQ1?,A1\nQ2?,A2\nQ3?,A3\n"  # 4 original rows


class TestUploadDatasetV2:
    def test_creates_langfuse_free_row(
        self, db: Session, user_api_key: TestAuthContext
    ) -> None:
        """FR-19: row has null langfuse id and points at the stored CSV."""
        name = f"v2-upload-{random_lower_string()}"
        with (
            patch(f"{_DATASET}.get_cloud_storage", return_value=MagicMock()),
            patch(
                f"{_DATASET}.upload_csv_to_object_store",
                return_value="s3://bucket/datasets/v2.csv",
            ),
        ):
            dataset = upload_dataset(
                session=db,
                csv_content=_CSV,
                dataset_name=name,
                description=None,
                duplication_factor=5,
                organization_id=user_api_key.organization_id,
                project_id=user_api_key.project_id,
            )

        persisted = db.get(EvaluationDataset, dataset.id)
        assert persisted is not None
        assert persisted.langfuse_dataset_id is None
        assert persisted.object_store_url == "s3://bucket/datasets/v2.csv"

    def test_stores_original_rows_and_factor_metadata(
        self, db: Session, user_api_key: TestAuthContext
    ) -> None:
        """FR-20: original CSV stored verbatim; metadata records the stored factor."""
        name = f"v2-meta-{random_lower_string()}"
        with (
            patch(f"{_DATASET}.get_cloud_storage", return_value=MagicMock()),
            patch(
                f"{_DATASET}.upload_csv_to_object_store",
                return_value="s3://bucket/datasets/v2.csv",
            ) as mock_upload,
        ):
            dataset = upload_dataset(
                session=db,
                csv_content=_CSV,
                dataset_name=name,
                description=None,
                duplication_factor=5,
                organization_id=user_api_key.organization_id,
                project_id=user_api_key.project_id,
            )

        # The bytes handed to S3 are the original rows, not a duplicated payload.
        assert mock_upload.call_args.kwargs["csv_content"] == _CSV

        meta = dataset.dataset_metadata
        # The removed run-time-duplication flag must not be written into v2 metadata.
        assert "duplicate_at_runtime" not in meta
        assert meta[DATASET_META_DUPLICATION_FACTOR] == 5
        assert meta[DATASET_META_ORIGINAL_ITEMS] == 4
        assert meta[DATASET_META_TOTAL_ITEMS] == 20  # 4 rows × factor 5

    def test_object_store_returns_no_url_raises_500(
        self, db: Session, user_api_key: TestAuthContext
    ) -> None:
        """S3 is the sole copy of the items, so a missing url is fatal."""
        with (
            patch(f"{_DATASET}.get_cloud_storage", return_value=MagicMock()),
            patch(f"{_DATASET}.upload_csv_to_object_store", return_value=None),
        ):
            with pytest.raises(HTTPException) as exc:
                upload_dataset(
                    session=db,
                    csv_content=_CSV,
                    dataset_name=f"v2-nourl-{random_lower_string()}",
                    description=None,
                    duplication_factor=2,
                    organization_id=user_api_key.organization_id,
                    project_id=user_api_key.project_id,
                )

        assert exc.value.status_code == 500

    def test_object_store_exception_raises_500(
        self, db: Session, user_api_key: TestAuthContext
    ) -> None:
        """A storage error is surfaced as a 500, never a dataset row without a CSV."""
        with (
            patch(f"{_DATASET}.get_cloud_storage", return_value=MagicMock()),
            patch(
                f"{_DATASET}.upload_csv_to_object_store",
                side_effect=RuntimeError("s3 down"),
            ),
        ):
            with pytest.raises(HTTPException) as exc:
                upload_dataset(
                    session=db,
                    csv_content=_CSV,
                    dataset_name=f"v2-s3err-{random_lower_string()}",
                    description=None,
                    duplication_factor=1,
                    organization_id=user_api_key.organization_id,
                    project_id=user_api_key.project_id,
                )

        assert exc.value.status_code == 500
