"""GCS bucket provider: signed-URL generation over Google Cloud Storage."""

import logging
from typing import Any
from datetime import timedelta
from urllib.parse import urlparse

from google.cloud import storage as gcs

from app.core.cloud.storage import CloudStorageError, build_gcp_sa_credentials
from app.services.buckets.providers.base import BaseBucketProvider

logger = logging.getLogger(__name__)

GCS_URI_SCHEME = "gs"


class GCSClient:
    # Signing derives the bucket from each URI. On the shared platform SA it is
    # confined to default_bucket, else any tenant could sign any object that SA
    # can read; a BYO SA may sign anything its own key can read.
    def __init__(
        self,
        storage_client: gcs.Client,
        default_bucket: str | None,
        restrict_to_default_bucket: bool = False,
    ):
        self.storage_client = storage_client
        self.default_bucket = default_bucket
        self.restrict_to_default_bucket = restrict_to_default_bucket


class GCSBucketProvider(BaseBucketProvider):
    """Bucket provider for Google Cloud Storage (``gs://`` scheme)."""

    SCHEME = GCS_URI_SCHEME

    def __init__(self, client: GCSClient):
        super().__init__(client)
        self.client = client

    @staticmethod
    def create_client(credentials: dict[str, Any]) -> GCSClient:
        """Build a signing-capable GCS client from the given credentials."""
        # Lazy: keeps the bucket registry importable without the LLM stack.
        from app.services.llm.providers.google_gcp import resolve_gcp_credentials

        resolved = resolve_gcp_credentials(credentials)
        sa_info, gcs_bucket = resolved.sa_info, resolved.gcs_bucket

        if not sa_info:
            raise ValueError(
                "GCS bucket provider requires a service-account key (sa_key), on "
                "the credentials or in platform settings, to sign URLs."
            )
        if not gcs_bucket:
            raise ValueError(
                "GCS bucket provider requires a gcs_bucket, on the credentials "
                "or in platform settings."
            )

        logger.info(
            f"[GCSBucketProvider.create_client] gcs creds | bucket={gcs_bucket}"
        )

        creds = build_gcp_sa_credentials(sa_info)
        storage_client = gcs.Client(project=resolved.project_id, credentials=creds)
        return GCSClient(
            storage_client=storage_client,
            default_bucket=gcs_bucket,
            restrict_to_default_bucket=not resolved.is_byo,
        )

    @staticmethod
    def _parse_gcs_uri(uri: str) -> tuple[str, str]:
        """Split ``gs://bucket/key`` into ``(bucket, key)``."""
        parsed = urlparse(uri)
        if parsed.scheme != GCS_URI_SCHEME or not parsed.netloc:
            raise ValueError(f"Invalid GCS URI '{uri}'; expected 'gs://bucket/key'.")
        key = parsed.path.lstrip("/")
        if not key:
            raise ValueError(f"GCS URI '{uri}' is missing an object key.")
        return parsed.netloc, key

    def get_signed_url(self, uri: str, expires_in: int) -> str:
        if expires_in < 1:
            raise ValueError(
                f"Signed-URL expiry must be at least 1 second, got {expires_in}."
            )
        expires_in = min(expires_in, self.MAX_SIGNED_URL_EXPIRY)
        bucket_name, key = self._parse_gcs_uri(uri)
        if (
            self.client.restrict_to_default_bucket
            and bucket_name != self.client.default_bucket
        ):
            logger.warning(
                f"[GCSBucketProvider.get_signed_url] Refused bucket outside the "
                f"platform bucket | bucket={bucket_name}"
            )
            raise ValueError(
                f"[KAAPI] Cannot sign '{uri}': only gs://{self.client.default_bucket} "
                f"is allowed without your own sa_key (code: 403)"
            )

        try:
            blob = self.client.storage_client.bucket(bucket_name).blob(key)
            signed_url = blob.generate_signed_url(
                version="v4",
                expiration=timedelta(seconds=expires_in),
                method="GET",
            )
        except Exception as e:
            logger.error(
                f"[GCSBucketProvider.get_signed_url] GCS signing failed | "
                f"bucket={bucket_name}, key={key}, error={e}",
                exc_info=True,
            )
            raise CloudStorageError(f"GCS signing failed: {e} ({uri})") from e

        logger.info(
            f"[GCSBucketProvider.get_signed_url] Signed URL generated | "
            f"bucket={bucket_name}, key={key}, expires_in={expires_in}"
        )
        return signed_url

    def get_bulk_signed_urls(self, uris: list[str], expires_in: int) -> dict[str, str]:
        """Sign each URI reusing this provider's single client."""
        logger.info(
            f"[GCSBucketProvider.get_bulk_signed_urls] Signing batch | "
            f"count={len(uris)}, expires_in={expires_in}"
        )
        return {uri: self.get_signed_url(uri, expires_in=expires_in) for uri in uris}
