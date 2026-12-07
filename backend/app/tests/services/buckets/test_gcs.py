"""Tests for the GCS bucket provider."""

from datetime import timedelta
from unittest.mock import MagicMock, patch

import pytest

from app.core.cloud.storage import CloudStorageError
from app.core.config import settings
from app.services.buckets.providers.gcs import (
    GCSBucketProvider,
    GCSClient,
)


def _make_provider() -> tuple[GCSBucketProvider, MagicMock]:
    """Build a provider over a mock storage client; return the blob mock too."""
    blob = MagicMock()
    storage_client = MagicMock()
    storage_client.bucket.return_value.blob.return_value = blob
    provider = GCSBucketProvider(
        client=GCSClient(storage_client=storage_client, default_bucket="b")
    )
    return provider, blob


class TestCreateClient:
    def test_uses_byok_credentials(self):
        byok_sa = {"project_id": "byok-project"}

        with (
            patch(
                "app.services.buckets.providers.gcs.build_gcp_sa_credentials"
            ) as mock_build,
            patch("app.services.buckets.providers.gcs.gcs.Client") as mock_client,
        ):
            client = GCSBucketProvider.create_client(
                {"gcs_bucket": "byok-bucket", "sa_key": byok_sa}
            )

        assert client.default_bucket == "byok-bucket"
        mock_build.assert_called_once_with(byok_sa)
        mock_client.assert_called_once_with(
            project="byok-project", credentials=mock_build.return_value
        )

    def test_missing_sa_info_raises(self):
        with (
            patch.multiple(settings, GCP_SA_KEY=""),
            pytest.raises(ValueError) as exc_info,
        ):
            GCSBucketProvider.create_client({"gcs_bucket": "b"})

        assert "sa_key" in str(exc_info.value)

    def test_missing_bucket_raises(self):
        with (
            patch.multiple(settings, GCS_AUDIO_BUCKET=""),
            pytest.raises(ValueError) as exc_info,
        ):
            GCSBucketProvider.create_client({"sa_key": {"project_id": "p"}})

        assert "gcs_bucket" in str(exc_info.value)

    def test_platform_sa_is_restricted_to_platform_bucket(self):
        with (
            patch.multiple(
                settings,
                GCP_SA_KEY='{"project_id": "kaapi"}',
                GCS_AUDIO_BUCKET="platform-bucket",
            ),
            patch("app.services.buckets.providers.gcs.build_gcp_sa_credentials"),
            patch("app.services.buckets.providers.gcs.gcs.Client"),
        ):
            client = GCSBucketProvider.create_client({"project_id": "ngo"})

        assert client.default_bucket == "platform-bucket"
        assert client.restrict_to_default_bucket is True

    def test_byok_sa_is_not_restricted(self):
        with (
            patch("app.services.buckets.providers.gcs.build_gcp_sa_credentials"),
            patch("app.services.buckets.providers.gcs.gcs.Client"),
        ):
            client = GCSBucketProvider.create_client(
                {"sa_key": {"project_id": "p"}, "gcs_bucket": "b"}
            )

        assert client.restrict_to_default_bucket is False


class TestParseGcsUri:
    def test_parses_bucket_and_key(self):
        assert GCSBucketProvider._parse_gcs_uri(
            "gs://my-bucket/path/to/object.wav"
        ) == ("my-bucket", "path/to/object.wav")

    def test_non_gs_scheme_raises(self):
        with pytest.raises(ValueError):
            GCSBucketProvider._parse_gcs_uri("s3://my-bucket/key")

    def test_missing_key_raises(self):
        with pytest.raises(ValueError):
            GCSBucketProvider._parse_gcs_uri("gs://my-bucket")


class TestGetSignedUrl:
    def test_signs_with_v4_and_get(self):
        provider, blob = _make_provider()
        blob.generate_signed_url.return_value = "https://signed.example/obj"

        url = provider.get_signed_url("gs://my-bucket/key.wav", expires_in=1800)

        assert url == "https://signed.example/obj"
        provider.client.storage_client.bucket.assert_called_once_with("my-bucket")
        provider.client.storage_client.bucket.return_value.blob.assert_called_once_with(
            "key.wav"
        )
        blob.generate_signed_url.assert_called_once_with(
            version="v4",
            expiration=timedelta(seconds=1800),
            method="GET",
        )

    def test_expiry_capped_at_max(self):
        provider, blob = _make_provider()
        blob.generate_signed_url.return_value = "https://signed.example/obj"

        provider.get_signed_url(
            "gs://my-bucket/key.wav",
            expires_in=provider.MAX_SIGNED_URL_EXPIRY + 10_000,
        )

        _, kwargs = blob.generate_signed_url.call_args
        assert kwargs["expiration"] == timedelta(seconds=provider.MAX_SIGNED_URL_EXPIRY)

    def test_expiry_below_one_raises(self):
        provider, _ = _make_provider()
        with pytest.raises(ValueError, match="at least 1 second"):
            provider.get_signed_url("gs://my-bucket/key.wav", expires_in=0)

    def test_restricted_client_refuses_other_buckets(self):
        provider, blob = _make_provider()
        provider.client.restrict_to_default_bucket = True

        with pytest.raises(ValueError, match="code: 403"):
            provider.get_signed_url("gs://other-tenant/secret.wav", expires_in=60)
        blob.generate_signed_url.assert_not_called()

    def test_restricted_client_signs_its_own_bucket(self):
        provider, blob = _make_provider()
        provider.client.restrict_to_default_bucket = True
        blob.generate_signed_url.return_value = "https://signed.example/obj"

        assert provider.get_signed_url("gs://b/key.wav", expires_in=60) == (
            "https://signed.example/obj"
        )

    def test_signing_failure_raises_cloud_storage_error(self):
        provider, blob = _make_provider()
        blob.generate_signed_url.side_effect = RuntimeError("no signer creds")
        with pytest.raises(CloudStorageError, match="GCS signing failed"):
            provider.get_signed_url("gs://my-bucket/key.wav", expires_in=1800)


class TestGetBulkSignedUrls:
    def test_returns_uri_to_url_map_reusing_one_client(self):
        provider, blob = _make_provider()
        blob.generate_signed_url.side_effect = [
            "https://signed.example/a",
            "https://signed.example/b",
        ]

        result = provider.get_bulk_signed_urls(
            ["gs://bucket/a.wav", "gs://bucket/b.wav"], expires_in=86400
        )

        assert result == {
            "gs://bucket/a.wav": "https://signed.example/a",
            "gs://bucket/b.wav": "https://signed.example/b",
        }
        assert blob.generate_signed_url.call_count == 2
