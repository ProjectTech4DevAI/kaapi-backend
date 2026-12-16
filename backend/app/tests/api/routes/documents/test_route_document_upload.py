import os
import mimetypes
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlparse
from unittest.mock import patch

import pytest
from moto import mock_aws
from sqlmodel import Session, select
from fastapi.testclient import TestClient

from app.core.cloud import AmazonCloudStorageClient
from app.core.config import settings
from app.models import Document
from app.tests.utils.document import (
    Route,
    WebCrawler,
    httpx_to_standard,
)
from app.tests.utils.auth import TestAuthContext


class WebUploader(WebCrawler):
    def put(
        self,
        route: Route,
        scratch: Path,
    ):
        (mtype, _) = mimetypes.guess_type(str(scratch))
        files = {"src": (str(scratch), scratch.open("rb"), mtype)}

        return self.client.post(
            str(route),
            headers={"X-API-KEY": self.user_api_key.key},
            files=files,
        )


@pytest.fixture
def scratch():
    with NamedTemporaryFile(mode="w", suffix=".txt") as fp:
        print("Hello World", file=fp, flush=True)
        yield Path(fp.name)


@pytest.fixture
def json_scratch():
    # Legacy assistants clone .json knowledge-base files
    with NamedTemporaryFile(mode="w", suffix=".json", delete=False) as fp:
        fp.write('{"name": "legacy assistant", "instructions": "be helpful"}')
        fp.flush()
        yield Path(fp.name)
        Path(fp.name).unlink()


@pytest.fixture
def route():
    return Route("")


@pytest.fixture
def uploader(client: TestClient, user_api_key: TestAuthContext):
    return WebUploader(client, user_api_key)


@pytest.fixture(scope="class")
def aws_credentials():
    os.environ["AWS_ACCESS_KEY_ID"] = "testing"
    os.environ["AWS_SECRET_ACCESS_KEY"] = "testing"
    os.environ["AWS_SECURITY_TOKEN"] = "testing"
    os.environ["AWS_SESSION_TOKEN"] = "testing"
    os.environ["AWS_DEFAULT_REGION"] = settings.AWS_DEFAULT_REGION


@mock_aws
@pytest.mark.usefixtures("aws_credentials")
class TestDocumentRouteUpload:
    def test_adds_to_database(
        self,
        db: Session,
        route: Route,
        scratch: Path,
        uploader: WebUploader,
    ) -> None:
        aws = AmazonCloudStorageClient()
        aws.create()

        response = httpx_to_standard(uploader.put(route, scratch))
        doc_id = response.data["id"]
        statement = select(Document).where(Document.id == doc_id)
        result = db.exec(statement).one()

        assert result.fname == str(scratch)

    def test_adds_to_S3(
        self,
        db: Session,
        route: Route,
        scratch: Path,
        uploader: WebUploader,
    ) -> None:
        aws = AmazonCloudStorageClient()
        aws.create()

        response = httpx_to_standard(uploader.put(route, scratch))
        doc_id = response.data["id"]

        # Get the document from database to access object_store_url
        statement = select(Document).where(Document.id == doc_id)
        result = db.exec(statement).one()

        url = urlparse(result.object_store_url)
        key = Path(url.path)
        key = key.relative_to(key.root)

        assert aws.client.head_object(Bucket=url.netloc, Key=str(key))

    def test_upload_basic(
        self,
        db: Session,
        route: Route,
        scratch: Path,
        uploader: WebUploader,
    ) -> None:
        """Test basic upload."""
        aws = AmazonCloudStorageClient()
        aws.create()

        response = httpx_to_standard(uploader.put(route, scratch))

        assert response.success is True
        assert "transformation_job" not in response.data
        assert "id" in response.data
        assert "fname" in response.data

    def test_upload_json(
        self,
        db: Session,
        route: Route,
        json_scratch: Path,
        uploader: WebUploader,
    ) -> None:
        """Legacy .json knowledge-base files upload."""
        aws = AmazonCloudStorageClient()
        aws.create()

        response = httpx_to_standard(uploader.put(route, json_scratch))

        assert response.success is True
        assert "transformation_job" not in response.data

        doc_id = response.data["id"]
        statement = select(Document).where(Document.id == doc_id)
        result = db.exec(statement).one()
        assert result.fname == str(json_scratch)

    def test_upload_with_unsupported_file_extension(
        self,
        db: Session,
        route: Route,
        uploader: WebUploader,
    ) -> None:
        """Test upload with unsupported file extension returns error."""
        aws = AmazonCloudStorageClient()
        aws.create()

        # Create a file with unsupported extension
        with NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as fp:
            fp.write("test content")
            fp.flush()
            unsupported_file = Path(fp.name)

        try:
            response = uploader.put(route, unsupported_file)
            assert response.status_code == 422
            error_data = response.json()
            assert "Unsupported file extension: .xyz" in error_data["error"]
        finally:
            unsupported_file.unlink()

    def test_upload_file_within_size_limit(
        self,
        db: Session,
        route: Route,
        scratch: Path,
        uploader: WebUploader,
    ) -> None:
        """Test that a file within the size limit uploads successfully."""
        aws = AmazonCloudStorageClient()
        aws.create()

        # Mock calculate_file_size to return a value just under the 25 MB limit (in KB)
        with patch(
            "app.api.routes.documents.document.calculate_file_size",
            return_value=25 * 1024 - 1,  # 25 MB - 1 KB
        ):
            response = uploader.put(route, scratch)

        assert response.status_code == 200

    def test_upload_file_exceeds_size_limit(
        self,
        db: Session,
        route: Route,
        scratch: Path,
        uploader: WebUploader,
    ) -> None:
        """Test that a file exceeding 25 MB returns a 413 error."""
        aws = AmazonCloudStorageClient()
        aws.create()

        # Mock calculate_file_size to return a value over the 25 MB limit (in KB)
        with patch(
            "app.api.routes.documents.document.calculate_file_size",
            return_value=25 * 1024 + 1,  # 25 MB + 1 KB
        ):
            response = uploader.put(route, scratch)

        assert response.status_code == 413
        print("response =", response.json())
        error_detail = response.json()["error"]
        assert "exceeds the maximum allowed size" in error_detail
        assert "25" in error_detail

    def test_upload_response_structure(
        self,
        db: Session,
        route: Route,
        scratch: Path,
        uploader: WebUploader,
    ) -> None:
        """Test the response structure for upload."""
        aws = AmazonCloudStorageClient()
        aws.create()

        response = httpx_to_standard(uploader.put(route, scratch))

        required_fields = [
            "id",
            "project_id",
            "fname",
            "inserted_at",
            "updated_at",
        ]
        for field in required_fields:
            assert field in response.data

        assert "transformation_job" not in response.data
