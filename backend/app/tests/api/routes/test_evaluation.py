from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from app.crud.evaluations.core import create_evaluation_run
from app.models import (
    EvaluationDataset,
    EvaluationRun,
)
from app.tests.utils.auth import TestAuthContext
from app.tests.utils.test_data import create_test_config, create_test_evaluation_dataset


class TestGetEvaluationRunStatus:
    """Test GET /evaluations/{evaluation_id} endpoint."""

    @pytest.fixture
    def create_test_dataset(
        self, db: Session, user_api_key: TestAuthContext
    ) -> EvaluationDataset:
        """Create a test dataset for evaluation runs."""
        return create_test_evaluation_dataset(
            db=db,
            organization_id=user_api_key.organization_id,
            project_id=user_api_key.project_id,
            name="test_dataset_for_runs",
            description="Test dataset",
            original_items_count=3,
            duplication_factor=1,
        )

    def test_get_evaluation_run_trace_info_not_completed(
        self,
        client: TestClient,
        user_api_key_header: dict[str, str],
        db: Session,
        user_api_key: TestAuthContext,
        create_test_dataset: EvaluationDataset,
    ) -> None:
        """Test requesting trace info for incomplete evaluation returns error."""
        # Create a config for the evaluation run
        config = create_test_config(db, project_id=user_api_key.project_id)

        eval_run = EvaluationRun(
            run_name="test_pending_run",
            dataset_name=create_test_dataset.name,
            dataset_id=create_test_dataset.id,
            config_id=config.id,
            config_version=1,
            status="pending",
            total_items=3,
            organization_id=user_api_key.organization_id,
            project_id=user_api_key.project_id,
        )
        db.add(eval_run)
        db.commit()
        db.refresh(eval_run)

        response = client.get(
            f"/api/v1/evaluations/{eval_run.id}",
            params={"get_trace_info": True},
            headers=user_api_key_header,
        )

        assert response.status_code == 200
        response_data = response.json()
        assert response_data["success"] is False
        assert "only available for completed evaluations" in response_data["error"]
        # Should still include the evaluation run data
        assert response_data["data"]["id"] == eval_run.id

    def test_get_evaluation_run_trace_info_completed(
        self,
        client: TestClient,
        user_api_key_header: dict[str, str],
        db: Session,
        user_api_key: TestAuthContext,
        create_test_dataset: EvaluationDataset,
    ) -> None:
        """Test requesting trace info for completed evaluation returns cached scores."""
        # Create a config for the evaluation run
        config = create_test_config(db, project_id=user_api_key.project_id)

        eval_run = EvaluationRun(
            run_name="test_completed_run",
            dataset_name=create_test_dataset.name,
            dataset_id=create_test_dataset.id,
            config_id=config.id,
            config_version=1,
            status="completed",
            total_items=3,
            score={
                "traces": [
                    {"trace_id": "trace1", "question": "Q1", "scores": []},
                ],
                "summary_scores": [],
            },
            organization_id=user_api_key.organization_id,
            project_id=user_api_key.project_id,
        )
        db.add(eval_run)
        db.commit()
        db.refresh(eval_run)

        response = client.get(
            f"/api/v1/evaluations/{eval_run.id}",
            params={"get_trace_info": True},
            headers=user_api_key_header,
        )

        assert response.status_code == 200
        response_data = response.json()
        assert response_data["success"] is True
        data = response_data["data"]
        assert data["id"] == eval_run.id
        assert data["status"] == "completed"
        assert "traces" in data["score"]

    def test_get_evaluation_run_not_found(
        self, client: TestClient, user_api_key_header: dict[str, str]
    ) -> None:
        """Test getting non-existent evaluation run returns 404."""
        response = client.get(
            "/api/v1/evaluations/99999",
            headers=user_api_key_header,
        )

        assert response.status_code == 404
        response_data = response.json()
        error_str = response_data.get(
            "detail", response_data.get("error", str(response_data))
        )
        assert "not found" in error_str.lower() or "not accessible" in error_str.lower()

    def test_get_evaluation_run_without_trace_info(
        self,
        client: TestClient,
        user_api_key_header: dict[str, str],
        db: Session,
        user_api_key: TestAuthContext,
        create_test_dataset: EvaluationDataset,
    ) -> None:
        """Test getting evaluation run without requesting trace info."""
        config = create_test_config(db, project_id=user_api_key.project_id)
        eval_run = EvaluationRun(
            run_name="test_simple_run",
            dataset_name=create_test_dataset.name,
            dataset_id=create_test_dataset.id,
            config_id=config.id,
            config_version=1,
            status="completed",
            total_items=3,
            organization_id=user_api_key.organization_id,
            project_id=user_api_key.project_id,
        )
        db.add(eval_run)
        db.commit()
        db.refresh(eval_run)

        response = client.get(
            f"/api/v1/evaluations/{eval_run.id}",
            headers=user_api_key_header,
        )

        assert response.status_code == 200
        response_data = response.json()
        assert response_data["success"] is True
        data = response_data["data"]
        assert data["id"] == eval_run.id
        assert data["status"] == "completed"

    def test_get_evaluation_run_resync_without_trace_info_fails(
        self,
        client: TestClient,
        user_api_key_header: dict[str, str],
        db: Session,
        user_api_key: TestAuthContext,
        create_test_dataset: EvaluationDataset,
    ) -> None:
        """Test that resync_score=true requires get_trace_info=true."""
        config = create_test_config(db, project_id=user_api_key.project_id)
        eval_run = EvaluationRun(
            run_name="test_run",
            dataset_name=create_test_dataset.name,
            dataset_id=create_test_dataset.id,
            config_id=config.id,
            config_version=1,
            status="completed",
            total_items=3,
            organization_id=user_api_key.organization_id,
            project_id=user_api_key.project_id,
        )
        db.add(eval_run)
        db.commit()
        db.refresh(eval_run)

        response = client.get(
            f"/api/v1/evaluations/{eval_run.id}",
            params={"resync_score": True},  # Missing get_trace_info=true
            headers=user_api_key_header,
        )

        assert response.status_code == 400
        response_data = response.json()
        error_str = response_data.get(
            "detail", response_data.get("error", str(response_data))
        )
        assert (
            "resync_score" in error_str.lower()
            and "get_trace_info" in error_str.lower()
        )

    def test_get_evaluation_run_grouped_format_without_trace_info_fails(
        self,
        client: TestClient,
        user_api_key_header: dict[str, str],
        db: Session,
        user_api_key: TestAuthContext,
        create_test_dataset: EvaluationDataset,
    ) -> None:
        eval_run = EvaluationRun(
            run_name="test_run",
            dataset_name=create_test_dataset.name,
            dataset_id=create_test_dataset.id,
            config={"model": "gpt-4o"},
            status="completed",
            total_items=3,
            organization_id=user_api_key.organization_id,
            project_id=user_api_key.project_id,
        )
        db.add(eval_run)
        db.commit()
        db.refresh(eval_run)

        response = client.get(
            f"/api/v1/evaluations/{eval_run.id}",
            params={"export_format": "grouped"},  # Missing get_trace_info=true
            headers=user_api_key_header,
        )

        assert response.status_code == 400
        response_data = response.json()
        error_str = response_data.get(
            "detail", response_data.get("error", str(response_data))
        )
        assert (
            "export_format" in error_str.lower()
            and "get_trace_info" in error_str.lower()
        )

    def test_get_evaluation_run_grouped_format_success(
        self,
        client: TestClient,
        user_api_key_header: dict[str, str],
        db: Session,
        user_api_key: TestAuthContext,
        create_test_dataset: EvaluationDataset,
    ) -> None:
        eval_run = EvaluationRun(
            run_name="test_run",
            dataset_name=create_test_dataset.name,
            dataset_id=create_test_dataset.id,
            config={"model": "gpt-4o"},
            status="completed",
            total_items=4,
            score={
                "traces": [
                    {
                        "trace_id": "trace-1a",
                        "question_id": 1,
                        "question": "What is Python?",
                        "ground_truth_answer": "A programming language",
                        "llm_answer": "Python is a high-level programming language",
                        "scores": [
                            {
                                "name": "cosine_similarity",
                                "value": 0.82,
                                "data_type": "NUMERIC",
                            }
                        ],
                    },
                    {
                        "trace_id": "trace-1b",
                        "question_id": 1,
                        "question": "What is Python?",
                        "ground_truth_answer": "A programming language",
                        "llm_answer": "Python is an interpreted language",
                        "scores": [
                            {
                                "name": "cosine_similarity",
                                "value": 0.75,
                                "data_type": "NUMERIC",
                            }
                        ],
                    },
                    # Row format - 1 trace for question_id=2
                    {
                        "trace_id": "trace-2a",
                        "question_id": 2,
                        "question": "What is Java?",
                        "ground_truth_answer": "An OOP language",
                        "llm_answer": "Java is a statically typed language",
                        "scores": [
                            {
                                "name": "cosine_similarity",
                                "value": 0.80,
                                "data_type": "NUMERIC",
                            }
                        ],
                    },
                ],
                "summary_scores": [
                    {
                        "avg": 0.79,
                        "std": 0.03,
                        "name": "cosine_similarity",
                        "data_type": "NUMERIC",
                        "total_pairs": 3,
                    }
                ],
            },
            organization_id=user_api_key.organization_id,
            project_id=user_api_key.project_id,
        )
        db.add(eval_run)
        db.commit()
        db.refresh(eval_run)

        response = client.get(
            f"/api/v1/evaluations/{eval_run.id}",
            params={
                "export_format": "grouped",
                "get_trace_info": True,
            },  # Missing get_trace_info=true
            headers=user_api_key_header,
        )

        assert response.status_code == 200
        response_data = response.json()
        assert response_data["success"] is True
        data = response_data["data"]
        assert data["id"] == eval_run.id
        assert data["status"] == "completed"

        traces = data["score"]["traces"]
        assert (
            isinstance(traces, list)
            and len(traces) > 0
            and "llm_answers" in traces[0]
            and isinstance(traces[0]["llm_answers"], list)
            and "trace_ids" in traces[0]
            and isinstance(traces[0]["trace_ids"], list)
        )


class TestListDatasets:
    """Test GET /evaluations/datasets endpoint."""

    @pytest.fixture
    def create_test_datasets(
        self, db: Session, user_api_key: TestAuthContext
    ) -> list[EvaluationDataset]:
        """Create multiple test datasets."""
        datasets = []
        for i in range(3):
            dataset = create_test_evaluation_dataset(
                db=db,
                organization_id=user_api_key.organization_id,
                project_id=user_api_key.project_id,
                name=f"test_dataset_list_{i}",
                description=f"Test dataset {i}",
                original_items_count=i + 1,
                duplication_factor=1,
            )
            datasets.append(dataset)
        return datasets

    def test_list_datasets_success(
        self,
        client: TestClient,
        user_api_key_header: dict[str, str],
        create_test_datasets: list[EvaluationDataset],
    ) -> None:
        """Test listing datasets returns all datasets."""
        response = client.get(
            "/api/v1/evaluations/datasets",
            headers=user_api_key_header,
        )

        assert response.status_code == 200, response.text
        response_data = response.json()
        assert response_data["success"] is True
        data = response_data["data"]
        assert isinstance(data, list)
        assert len(data) >= 3

    def test_list_datasets_empty(
        self,
        client: TestClient,
        user_api_key_header: dict[str, str],
    ) -> None:
        """Test listing datasets when none exist returns empty list."""
        response = client.get(
            "/api/v1/evaluations/datasets",
            headers=user_api_key_header,
        )

        assert response.status_code == 200, response.text
        response_data = response.json()
        assert response_data["success"] is True
        data = response_data["data"]
        assert isinstance(data, list)

    def test_list_datasets_pagination(
        self,
        client: TestClient,
        user_api_key_header: dict[str, str],
        create_test_datasets: list[EvaluationDataset],
    ) -> None:
        """Test listing datasets with pagination."""
        response = client.get(
            "/api/v1/evaluations/datasets",
            params={"limit": 2, "offset": 0},
            headers=user_api_key_header,
        )

        assert response.status_code == 200, response.text
        response_data = response.json()
        assert response_data["success"] is True
        data = response_data["data"]
        assert isinstance(data, list)
        assert len(data) <= 2

    def test_list_datasets_without_authentication(
        self,
        client: TestClient,
    ) -> None:
        """Test listing datasets requires authentication."""
        response = client.get("/api/v1/evaluations/datasets")
        assert response.status_code == 401


class TestListEvaluationRuns:
    """Test GET /evaluations endpoint."""

    @pytest.fixture
    def create_test_dataset(
        self, db: Session, user_api_key: TestAuthContext
    ) -> EvaluationDataset:
        """Create a test dataset for evaluation runs."""
        return create_test_evaluation_dataset(
            db=db,
            organization_id=user_api_key.organization_id,
            project_id=user_api_key.project_id,
            name="test_dataset_for_list_runs",
            description="Test dataset",
            original_items_count=3,
            duplication_factor=1,
        )

    def test_list_evaluation_runs_success(
        self,
        client: TestClient,
        user_api_key_header: dict[str, str],
        db: Session,
        user_api_key: TestAuthContext,
        create_test_dataset: EvaluationDataset,
    ) -> None:
        """Test listing evaluation runs returns results."""
        config = create_test_config(db, project_id=user_api_key.project_id)

        for i in range(2):
            eval_run = EvaluationRun(
                run_name=f"test_list_run_{i}",
                dataset_name=create_test_dataset.name,
                dataset_id=create_test_dataset.id,
                config_id=config.id,
                config_version=1,
                status="completed",
                total_items=3,
                organization_id=user_api_key.organization_id,
                project_id=user_api_key.project_id,
            )
            db.add(eval_run)
        db.commit()

        response = client.get(
            "/api/v1/evaluations",
            headers=user_api_key_header,
        )

        assert response.status_code == 200, response.text
        response_data = response.json()
        assert response_data["success"] is True
        data = response_data["data"]
        assert isinstance(data, list)
        assert len(data) >= 2

    def test_list_evaluation_runs_empty(
        self,
        client: TestClient,
        user_api_key_header: dict[str, str],
    ) -> None:
        """Test listing evaluation runs when none exist."""
        response = client.get(
            "/api/v1/evaluations",
            headers=user_api_key_header,
        )

        assert response.status_code == 200, response.text
        response_data = response.json()
        assert response_data["success"] is True
        data = response_data["data"]
        assert isinstance(data, list)

    def test_list_evaluation_runs_without_authentication(
        self,
        client: TestClient,
    ) -> None:
        """Test listing evaluation runs requires authentication."""
        response = client.get("/api/v1/evaluations")
        assert response.status_code == 401

    def test_list_evaluation_runs_filtered_by_dataset_id(
        self,
        client: TestClient,
        user_api_key_header: dict[str, str],
        db: Session,
        user_api_key: TestAuthContext,
        create_test_dataset: EvaluationDataset,
    ) -> None:
        other_dataset = create_test_evaluation_dataset(
            db=db,
            organization_id=user_api_key.organization_id,
            project_id=user_api_key.project_id,
            name="other_dataset_for_list_runs",
        )
        config = create_test_config(db, project_id=user_api_key.project_id)

        run = create_evaluation_run(
            session=db,
            run_name="run_on_filtered_dataset",
            dataset_name=create_test_dataset.name,
            dataset_id=create_test_dataset.id,
            config_id=config.id,
            config_version=1,
            organization_id=user_api_key.organization_id,
            project_id=user_api_key.project_id,
        )
        create_evaluation_run(
            session=db,
            run_name="run_on_other_dataset",
            dataset_name=other_dataset.name,
            dataset_id=other_dataset.id,
            config_id=config.id,
            config_version=1,
            organization_id=user_api_key.organization_id,
            project_id=user_api_key.project_id,
        )

        response = client.get(
            "/api/v1/evaluations",
            params={"dataset_id": create_test_dataset.id},
            headers=user_api_key_header,
        )

        assert response.status_code == 200, response.text
        data = response.json()["data"]
        assert [r["run_name"] for r in data] == [run.run_name]
        assert data[0]["dataset_id"] == create_test_dataset.id

    def test_list_evaluation_runs_without_dataset_id_returns_all_datasets(
        self,
        client: TestClient,
        user_api_key_header: dict[str, str],
        db: Session,
        user_api_key: TestAuthContext,
        create_test_dataset: EvaluationDataset,
    ) -> None:
        other_dataset = create_test_evaluation_dataset(
            db=db,
            organization_id=user_api_key.organization_id,
            project_id=user_api_key.project_id,
            name="other_dataset_for_unfiltered_list",
        )
        config = create_test_config(db, project_id=user_api_key.project_id)

        for run_name, dataset in (
            ("run_unfiltered_a", create_test_dataset),
            ("run_unfiltered_b", other_dataset),
        ):
            create_evaluation_run(
                session=db,
                run_name=run_name,
                dataset_name=dataset.name,
                dataset_id=dataset.id,
                config_id=config.id,
                config_version=1,
                organization_id=user_api_key.organization_id,
                project_id=user_api_key.project_id,
            )

        response = client.get(
            "/api/v1/evaluations",
            headers=user_api_key_header,
        )

        assert response.status_code == 200, response.text
        data = response.json()["data"]
        assert {r["run_name"] for r in data} == {"run_unfiltered_a", "run_unfiltered_b"}


class TestEvaluationRouterOrdering:
    """Regression tests for router ordering (evaluation vs dataset/stt routes).

    The evaluation router has GET /evaluations/{evaluation_id} which can intercept
    requests to GET /evaluations/datasets if registered before the dataset router.
    These tests ensure the router ordering is correct.
    """

    def test_dataset_list_not_intercepted_by_evaluation_route(
        self,
        client: TestClient,
        user_api_key_header: dict[str, str],
    ) -> None:
        """GET /evaluations/datasets must route to dataset list, not evaluation get.

        If evaluation router is registered before dataset router,
        GET /evaluations/datasets would match GET /evaluations/{evaluation_id}
        with evaluation_id='datasets', returning a 422 instead of the dataset list.
        """
        response = client.get(
            "/api/v1/evaluations/datasets",
            headers=user_api_key_header,
        )

        # Must be 200 (dataset list), not 422 (type validation error)
        assert response.status_code == 200, (
            f"Expected 200 but got {response.status_code}. "
            f"This likely means the evaluation router's "
            f"GET /evaluations/{{evaluation_id}} is intercepting "
            f"GET /evaluations/datasets. Check router ordering in "
            f"app/api/routes/evaluations/__init__.py"
        )
        response_data = response.json()
        assert response_data["success"] is True
        assert isinstance(response_data["data"], list)

    def test_evaluation_get_by_id_still_works(
        self,
        client: TestClient,
        user_api_key_header: dict[str, str],
        db: Session,
        user_api_key: TestAuthContext,
    ) -> None:
        """GET /evaluations/{id} still works correctly after router reordering."""
        dataset = create_test_evaluation_dataset(
            db=db,
            organization_id=user_api_key.organization_id,
            project_id=user_api_key.project_id,
        )
        config = create_test_config(db, project_id=user_api_key.project_id)

        eval_run = EvaluationRun(
            run_name="test_router_ordering",
            dataset_name=dataset.name,
            dataset_id=dataset.id,
            config_id=config.id,
            config_version=1,
            status="completed",
            total_items=3,
            organization_id=user_api_key.organization_id,
            project_id=user_api_key.project_id,
        )
        db.add(eval_run)
        db.commit()
        db.refresh(eval_run)

        response = client.get(
            f"/api/v1/evaluations/{eval_run.id}",
            headers=user_api_key_header,
        )

        assert response.status_code == 200
        response_data = response.json()
        assert response_data["success"] is True
        assert response_data["data"]["id"] == eval_run.id


class TestGetDataset:
    """Test GET /evaluations/datasets/{dataset_id} endpoint."""

    @pytest.fixture
    def create_test_dataset(
        self, db: Session, user_api_key: TestAuthContext
    ) -> EvaluationDataset:
        """Create a test dataset."""
        return create_test_evaluation_dataset(
            db=db,
            organization_id=user_api_key.organization_id,
            project_id=user_api_key.project_id,
            name="test_dataset_get",
            description="Test dataset for GET",
            original_items_count=5,
            duplication_factor=2,
        )

    def test_get_dataset_success(
        self,
        client: TestClient,
        user_api_key_header: dict[str, str],
        create_test_dataset: EvaluationDataset,
    ) -> None:
        """Test successfully getting a dataset by ID."""
        response = client.get(
            f"/api/v1/evaluations/datasets/{create_test_dataset.id}",
            headers=user_api_key_header,
        )

        assert response.status_code == 200
        response_data = response.json()
        assert response_data["success"] is True
        data = response_data["data"]

        assert data["dataset_id"] == create_test_dataset.id
        assert data["dataset_name"] == "test_dataset_get"
        assert data["original_items"] == 5
        assert data["total_items"] == 10
        assert data["duplication_factor"] == 2
        assert data["langfuse_dataset_id"].startswith("langfuse")
        assert data["object_store_url"].startswith("s3://test/")

    def test_get_dataset_not_found(
        self, client: TestClient, user_api_key_header: dict[str, str]
    ) -> None:
        """Test getting non-existent dataset returns 404."""
        response = client.get(
            "/api/v1/evaluations/datasets/99999",
            headers=user_api_key_header,
        )

        assert response.status_code == 404
        response_data = response.json()
        error_str = response_data.get(
            "detail", response_data.get("error", str(response_data))
        )
        assert "not found" in error_str.lower() or "not accessible" in error_str.lower()

    def test_default_no_signed_url(
        self,
        db: Session,
        client: TestClient,
        user_api_key: TestAuthContext,
    ) -> None:
        """Test that signed_url is not included by default."""
        dataset = create_test_evaluation_dataset(
            db=db,
            organization_id=user_api_key.organization_id,
            project_id=user_api_key.project_id,
        )
        response = client.get(
            f"/api/v1/evaluations/datasets/{dataset.id}",
            headers={"X-API-KEY": user_api_key.key},
        )
        assert response.status_code == 200
        assert response.json()["data"].get("signed_url") is None

    def test_include_signed_url(
        self,
        db: Session,
        client: TestClient,
        user_api_key: TestAuthContext,
    ) -> None:
        """Test that signed_url is returned when requested."""
        dataset = create_test_evaluation_dataset(
            db=db,
            organization_id=user_api_key.organization_id,
            project_id=user_api_key.project_id,
        )
        with patch("app.api.routes.evaluations.dataset.get_cloud_storage") as mock:
            mock.return_value.get_signed_url.return_value = "https://signed.url"
            response = client.get(
                f"/api/v1/evaluations/datasets/{dataset.id}",
                headers={"X-API-KEY": user_api_key.key},
                params={"include_signed_url": True},
            )
        assert response.json()["data"]["signed_url"] == "https://signed.url"

    def test_no_object_store_url_skips_signing(
        self,
        db: Session,
        client: TestClient,
        user_api_key: TestAuthContext,
    ) -> None:
        """Test that signing is skipped when dataset has no object_store_url."""
        dataset = create_test_evaluation_dataset(
            db=db,
            organization_id=user_api_key.organization_id,
            project_id=user_api_key.project_id,
        )
        dataset.object_store_url = None
        db.add(dataset)
        db.commit()

        with patch("app.api.routes.evaluations.dataset.get_cloud_storage") as mock:
            response = client.get(
                f"/api/v1/evaluations/datasets/{dataset.id}",
                headers={"X-API-KEY": user_api_key.key},
                params={"include_signed_url": True},
            )
            mock.assert_not_called()
        assert response.json()["data"].get("signed_url") is None


class TestDeleteDataset:
    """Test DELETE /evaluations/datasets/{dataset_id} endpoint."""

    @pytest.fixture
    def create_test_dataset(
        self, db: Session, user_api_key: TestAuthContext
    ) -> EvaluationDataset:
        """Create a test dataset for deletion."""
        return create_test_evaluation_dataset(
            db=db,
            organization_id=user_api_key.organization_id,
            project_id=user_api_key.project_id,
            name="test_dataset_delete",
            description="Test dataset for deletion",
            original_items_count=3,
            duplication_factor=1,
        )

    def test_delete_dataset_success(
        self,
        client: TestClient,
        user_api_key_header: dict[str, str],
        create_test_dataset: EvaluationDataset,
        db: Session,
    ) -> None:
        """Test successfully deleting a dataset."""
        dataset_id = create_test_dataset.id

        response = client.delete(
            f"/api/v1/evaluations/datasets/{dataset_id}",
            headers=user_api_key_header,
        )

        assert response.status_code == 200
        response_data = response.json()
        assert response_data["success"] is True
        data = response_data["data"]
        assert data["dataset_id"] == dataset_id
        assert "message" in data

        verify_response = client.get(
            f"/api/v1/evaluations/datasets/{dataset_id}",
            headers=user_api_key_header,
        )
        assert verify_response.status_code == 404

    def test_delete_dataset_not_found(
        self, client: TestClient, user_api_key_header: dict[str, str]
    ) -> None:
        """Test deleting non-existent dataset returns 404."""
        response = client.delete(
            "/api/v1/evaluations/datasets/99999",
            headers=user_api_key_header,
        )

        assert response.status_code == 404
        response_data = response.json()
        error_str = response_data.get(
            "detail", response_data.get("error", str(response_data))
        )
        assert "not found" in error_str.lower()
