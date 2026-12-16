import os
import mimetypes
import filetype
from sqlmodel import Session
from uuid import UUID, uuid4
import logging
import functools as ft
from pathlib import Path
from dataclasses import dataclass, asdict
from urllib.parse import ParseResult, quote, unquote, urlparse, urlunparse

from abc import ABC, abstractmethod
from typing import Any, NamedTuple
import boto3
from fastapi import UploadFile
from botocore.config import Config
from botocore.exceptions import ClientError
from botocore.response import StreamingBody
from google.cloud import storage as gcs
from google.oauth2 import service_account

from app.core.config import settings


def _mask(value: str | None) -> str:
    # Lazy to break a top-level cycle: app.utils transitively imports
    # app.services.llm.providers, which imports this module.
    from app.utils import mask_string

    return mask_string(value)


logger = logging.getLogger(__name__)

# Single attempt so a caller's timeout bounds the whole call, not each retry.
TIMEOUT_CLIENT_MAX_ATTEMPTS = 1


def _attachment_disposition(filename: str) -> str:
    """
    Build a Content-Disposition header that forces a download.
    """
    ascii_fallback = (
        filename.encode("ascii", "replace").decode("ascii").replace('"', "")
    )
    return (
        f"attachment; filename=\"{ascii_fallback}\"; filename*=UTF-8''{quote(filename)}"
    )


class CloudStorageError(Exception):
    pass


class ObjectNotFoundError(CloudStorageError):
    pass


MISSING_OBJECT_CODES = ("404", "NoSuchKey")


def _to_storage_error(err: ClientError, url: str) -> CloudStorageError:
    """Map a botocore ClientError onto the storage exception hierarchy."""
    message = f'AWS Error: "{err}" ({url})'
    code = err.response.get("Error", {}).get("Code")
    if code in MISSING_OBJECT_CODES:
        return ObjectNotFoundError(message)
    return CloudStorageError(message)


# S3 user-metadata key that carries the client's filename, signed into the upload
# ticket so the client cannot change it and registration can read it back.
FILENAME_METADATA_KEY = "filename"


class UploadTicket(NamedTuple):
    url: str
    # Form fields the client must POST alongside the file, the file part last.
    fields: dict[str, str]
    # Effective expiry after capping, which may be shorter than what the caller asked for.
    expires_in: int


class StoredObject(NamedTuple):
    size_kb: float
    # The client filename recovered from object metadata, None if the object carries none.
    filename: str | None


class AmazonCloudStorageClient:
    def __init__(self, timeout: float | None = None):
        self.timeout = timeout

    @ft.cached_property
    def client(self):
        kwargs = {
            "region_name": os.environ.get(
                "AWS_DEFAULT_REGION", settings.AWS_DEFAULT_REGION
            )
        }
        if settings.ENVIRONMENT == "development":
            kwargs["aws_access_key_id"] = os.environ.get(
                "AWS_ACCESS_KEY_ID", settings.AWS_ACCESS_KEY_ID
            )
            kwargs["aws_secret_access_key"] = os.environ.get(
                "AWS_SECRET_ACCESS_KEY", settings.AWS_SECRET_ACCESS_KEY
            )

        if self.timeout is not None:
            kwargs["config"] = Config(
                connect_timeout=self.timeout,
                read_timeout=self.timeout,
                retries={"total_max_attempts": TIMEOUT_CLIENT_MAX_ATTEMPTS},
            )

        client = boto3.client("s3", **kwargs)
        return client

    def create(self):
        try:
            self.client.head_bucket(Bucket=settings.AWS_S3_BUCKET)
        except ValueError as err:
            logger.error(
                f"[AmazonCloudStorageClient.create] Invalid bucket configuration | "
                f"{{'bucket': '{_mask(settings.AWS_S3_BUCKET)}', 'error': '{str(err)}'}}",
                exc_info=True,
            )
            raise CloudStorageError(err) from err
        except ClientError as err:
            response = int(err.response["Error"]["Code"])
            if response != 404:
                logger.error(
                    f"[AmazonCloudStorageClient.create] Unexpected AWS error | "
                    f"{{'bucket': '{_mask(settings.AWS_S3_BUCKET)}', 'error': '{str(err)}', 'code': {response}}}",
                    exc_info=True,
                )
                raise CloudStorageError(err) from err
            logger.warning(
                f"[AmazonCloudStorageClient.create] Bucket not found, creating | "
                f"{{'bucket': '{_mask(settings.AWS_S3_BUCKET)}'}}"
            )
            try:
                self.client.create_bucket(
                    Bucket=settings.AWS_S3_BUCKET,
                    CreateBucketConfiguration={
                        "LocationConstraint": settings.AWS_DEFAULT_REGION,
                    },
                )
                logger.info(
                    f"[AmazonCloudStorageClient.create] Bucket created successfully | "
                    f"{{'bucket': '{_mask(settings.AWS_S3_BUCKET)}'}}"
                )
            except ClientError as create_err:
                logger.error(
                    f"[AmazonCloudStorageClient.create] Failed to create bucket | "
                    f"{{'bucket': '{_mask(settings.AWS_S3_BUCKET)}', 'error': '{str(create_err)}'}}",
                    exc_info=True,
                )
                raise CloudStorageError(create_err) from create_err


@dataclass(frozen=True)
class SimpleStorageName:
    Key: str
    Bucket: str = settings.AWS_S3_BUCKET

    def __str__(self):
        return urlunparse(self.to_url())

    def to_url(self):
        kwargs = {
            "scheme": "s3",
            "netloc": self.Bucket,
            "path": self.Key,
        }
        for k in ParseResult._fields:
            kwargs.setdefault(k)
        return ParseResult(**kwargs)

    @classmethod
    def from_url(cls, url: str):
        url = urlparse(url)
        path = Path(url.path)
        if path.is_absolute():
            path = path.relative_to(path.root)
        return cls(Bucket=url.netloc, Key=str(path))


# Unregistered uploads. Unrelated to the staging *environment*: this is a holding
# area, and one literal-prefix lifecycle rule reaps it for every project.
PENDING_PREFIX = "pending"
PENDING_TTL_DAYS = 1

LLM_AUDIO_PREFIX = "llm-audio"


class CloudStorage(ABC):
    def __init__(self, project_id: int, storage_path: UUID):
        self.project_id = project_id
        self.storage_path = str(storage_path)

    def url_for(
        self, file_path: Path, root_prefix: str | None = None
    ) -> SimpleStorageName:
        """Resolve a project-relative path into a fully qualified storage name.

        The single place a key is built — callers never join storage_path themselves.

        Args:
            file_path: Path relative to the project's storage root.
            root_prefix: Literal prefix placed *ahead of* storage_path, so a single
                S3 lifecycle rule matches it across every project. ``PENDING_PREFIX``
                is the holding area for unregistered uploads, deleted after
                ``PENDING_TTL_DAYS``; ``LLM_AUDIO_PREFIX`` holds LLM call audio,
                deleted after the llm_call retention window. Leave as None for
                objects that are never expired.
        """
        if file_path.is_absolute():
            raise ValueError("file_path must be relative to the project's storage root")
        roots = (
            (root_prefix, self.storage_path) if root_prefix else (self.storage_path,)
        )
        return SimpleStorageName(Path(*roots, file_path).as_posix())

    @abstractmethod
    def put(
        self, source: UploadFile, filepath: Path, root_prefix: str | None = None
    ) -> SimpleStorageName:
        """Upload a file to storage"""
        pass

    @abstractmethod
    def stream(self, url: str) -> StreamingBody:
        """Stream a file from storage"""
        pass

    @abstractmethod
    def get(self, url: str) -> bytes:
        """Get file contents as bytes (for files that fit in memory)"""
        pass

    @abstractmethod
    def get_file_size_kb(self, url: str) -> float:
        """Return the file size in KB"""
        pass

    @abstractmethod
    def head(self, url: str) -> StoredObject:
        """Return the object's size and the filename recorded in its metadata."""
        pass

    @abstractmethod
    def get_signed_url(
        self, url: str, expires_in: int = 3600, filename: str | None = None
    ) -> str:
        """Generate a signed URL with an optional expiry"""
        pass

    @abstractmethod
    def create_upload_ticket(
        self,
        file_path: Path,
        *,
        filename: str,
        max_bytes: int,
        expires_in: int = 3600,
    ) -> UploadTicket:
        """Create a pre-signed POST the client uploads a file directly to.

        The ticket caps the body at max_bytes (S3 rejects anything larger at the
        edge) and pins filename into signed metadata so the client cannot change it.
        Always resolves under PENDING_PREFIX: nothing is ever presigned to a final
        key, or an abandoned upload would be indistinguishable from a document.
        """
        pass

    @abstractmethod
    def copy(self, source_url: str, destination: Path) -> SimpleStorageName:
        """Server-side copy of an existing object to a project-relative path"""
        pass

    @abstractmethod
    def delete(self, url: str) -> None:
        """Delete a file from storage"""
        pass


class AmazonCloudStorage(CloudStorage):
    def __init__(
        self, project_id: int, storage_path: UUID, timeout: float | None = None
    ):
        super().__init__(project_id, storage_path)
        self.aws = AmazonCloudStorageClient(timeout=timeout)

    def put(
        self, source: UploadFile, file_path: Path, root_prefix: str | None = None
    ) -> SimpleStorageName:
        destination = self.url_for(file_path, root_prefix=root_prefix)
        kwargs = asdict(destination)

        try:
            self.aws.client.upload_fileobj(
                source.file,
                ExtraArgs={
                    "ContentType": source.content_type,
                },
                **kwargs,
            )
            logger.info(
                f"[AmazonCloudStorage.put] File uploaded successfully | "
                f"{{'project_id': '{self.project_id}', 'bucket': '{_mask(destination.Bucket)}', 'key': '{_mask(destination.Key)}'}}"
            )
        except ClientError as err:
            logger.error(
                f"[AmazonCloudStorage.put] AWS upload error | "
                f"{{'project_id': '{self.project_id}', 'bucket': '{_mask(destination.Bucket)}', 'key': '{_mask(destination.Key)}', 'error': '{str(err)}'}}",
                exc_info=True,
            )
            raise CloudStorageError(f'AWS Error: "{err}"') from err

        return destination

    def stream(self, url: str) -> StreamingBody:
        name = SimpleStorageName.from_url(url)
        kwargs = asdict(name)
        try:
            body = self.aws.client.get_object(**kwargs).get("Body")
            logger.info(
                f"[AmazonCloudStorage.stream] File streamed successfully | "
                f"{{'project_id': '{self.project_id}', 'bucket': '{_mask(name.Bucket)}', 'key': '{_mask(name.Key)}'}}"
            )
            return body
        except ClientError as err:
            logger.error(
                f"[AmazonCloudStorage.stream] AWS stream error | "
                f"{{'project_id': '{self.project_id}', 'bucket': '{_mask(name.Bucket)}', 'key': '{_mask(name.Key)}', 'error': '{str(err)}'}}",
                exc_info=True,
            )
            raise _to_storage_error(err, url) from err

    def get(self, url: str) -> bytes:
        name = SimpleStorageName.from_url(url)
        kwargs = asdict(name)
        try:
            body = self.aws.client.get_object(**kwargs).get("Body")
            content = body.read()
            logger.info(
                f"[AmazonCloudStorage.get] File retrieved successfully | "
                f"{{'project_id': '{self.project_id}', 'bucket': '{_mask(name.Bucket)}', 'key': '{_mask(name.Key)}', 'size_bytes': {len(content)}}}"
            )
            return content
        except ClientError as err:
            logger.error(
                f"[AmazonCloudStorage.get] AWS get error | "
                f"{{'project_id': '{self.project_id}', 'bucket': '{_mask(name.Bucket)}', 'key': '{_mask(name.Key)}', 'error': '{str(err)}'}}",
                exc_info=True,
            )
            raise _to_storage_error(err, url) from err

    def get_file_size_kb(self, url: str) -> float:
        name = SimpleStorageName.from_url(url)
        kwargs = asdict(name)
        try:
            response = self.aws.client.head_object(**kwargs)
            size_bytes = response["ContentLength"]
            size_kb = round(size_bytes / 1024, 2)
            logger.info(
                f"[AmazonCloudStorage.get_file_size_kb] File size retrieved successfully | "
                f"{{'project_id': '{self.project_id}', 'bucket': '{_mask(name.Bucket)}', 'key': '{_mask(name.Key)}', 'size_kb': {size_kb}}}"
            )
            return size_kb
        except ClientError as err:
            logger.error(
                f"[AmazonCloudStorage.get_file_size_kb] AWS head object error | "
                f"{{'project_id': '{self.project_id}', 'bucket': '{_mask(name.Bucket)}', 'key': '{_mask(name.Key)}', 'error': '{str(err)}'}}",
                exc_info=True,
            )
            raise _to_storage_error(err, url) from err

    def head(self, url: str) -> StoredObject:
        name = SimpleStorageName.from_url(url)
        try:
            response = self.aws.client.head_object(**asdict(name))
        except ClientError as err:
            storage_error = _to_storage_error(err, url)
            log = (
                logger.warning
                if isinstance(storage_error, ObjectNotFoundError)
                else logger.error
            )
            log(
                f"[AmazonCloudStorage.head] AWS head object error | "
                f"{{'project_id': '{self.project_id}', 'bucket': '{_mask(name.Bucket)}', 'key': '{_mask(name.Key)}', 'error': '{str(err)}'}}",
                exc_info=True,
            )
            raise storage_error from err

        encoded = response.get("Metadata", {}).get(FILENAME_METADATA_KEY)
        return StoredObject(
            size_kb=round(response["ContentLength"] / 1024, 2),
            filename=unquote(encoded) if encoded else None,
        )

    # Maximum allowed expiry for signed URLs (24 hours)
    MAX_SIGNED_URL_EXPIRY = 86400

    def get_signed_url(
        self, url: str, expires_in: int = 3600, filename: str | None = None
    ) -> str:
        """
        Generate a signed S3 URL for the given file.
        :param url: S3 url (e.g., s3://bucket/key)
        :param expires_in: Expiry time in seconds (default: 1 hour, max: 24 hours)
        :param filename: When set, the URL forces a download under this name
        :return: Signed URL as string
        """
        # Cap expiry at maximum allowed value to prevent excessively long-lived URLs
        expires_in = min(expires_in, self.MAX_SIGNED_URL_EXPIRY)

        name = SimpleStorageName.from_url(url)
        try:
            params: dict[str, str] = {"Bucket": name.Bucket, "Key": name.Key}
            if filename:
                params["ResponseContentDisposition"] = _attachment_disposition(filename)
            signed_url = self.aws.client.generate_presigned_url(
                "get_object",
                Params=params,
                ExpiresIn=expires_in,
            )
            logger.info(
                f"[AmazonCloudStorage.get_signed_url] Signed URL generated | "
                f"{{'project_id': '{self.project_id}', 'bucket': '{_mask(name.Bucket)}', 'key': '{_mask(name.Key)}'}}"
            )
            return signed_url
        except ClientError as err:
            logger.error(
                f"[AmazonCloudStorage.get_signed_url] AWS presign error | "
                f"{{'project_id': '{self.project_id}', 'bucket': '{_mask(name.Bucket)}', 'key': '{_mask(name.Key)}', 'error': '{str(err)}'}}",
                exc_info=True,
            )
            raise CloudStorageError(f'AWS Error: "{err}" ({url})') from err

    def create_upload_ticket(
        self,
        file_path: Path,
        *,
        filename: str,
        max_bytes: int,
        expires_in: int = 3600,
    ) -> UploadTicket:
        """
        Pre-signed POST the client uploads to, under PENDING_PREFIX. The size cap is
        enforced by S3 at the edge, and the filename is signed into metadata so it
        cannot be swapped between issuing the ticket and registration.
        """
        expires_in = min(expires_in, self.MAX_SIGNED_URL_EXPIRY)

        name = self.url_for(file_path, root_prefix=PENDING_PREFIX)
        encoded = quote(filename)
        meta_field = f"x-amz-meta-{FILENAME_METADATA_KEY}"
        try:
            post = self.aws.client.generate_presigned_post(
                name.Bucket,
                name.Key,
                Fields={meta_field: encoded},
                Conditions=[
                    ["content-length-range", 1, max_bytes],
                    {meta_field: encoded},
                ],
                ExpiresIn=expires_in,
            )
            return UploadTicket(
                url=post["url"], fields=post["fields"], expires_in=expires_in
            )
        except ClientError as err:
            logger.error(
                f"[AmazonCloudStorage.create_upload_ticket] AWS presign error | "
                f"{{'project_id': '{self.project_id}', 'bucket': '{_mask(name.Bucket)}', 'key': '{_mask(name.Key)}', 'error': '{str(err)}'}}",
                exc_info=True,
            )
            raise _to_storage_error(err, str(name)) from err

    def copy(self, source_url: str, destination: Path) -> SimpleStorageName:
        source = SimpleStorageName.from_url(source_url)
        target = self.url_for(destination)
        try:
            self.aws.client.copy_object(
                Bucket=target.Bucket,
                Key=target.Key,
                CopySource={"Bucket": source.Bucket, "Key": source.Key},
            )
            return target
        except ClientError as err:
            logger.error(
                f"[AmazonCloudStorage.copy] AWS copy error | "
                f"{{'project_id': '{self.project_id}', 'bucket': '{_mask(target.Bucket)}', 'source_key': '{_mask(source.Key)}', 'key': '{_mask(target.Key)}', 'error': '{str(err)}'}}",
                exc_info=True,
            )
            raise _to_storage_error(err, source_url) from err

    def delete(self, url: str) -> None:
        name = SimpleStorageName.from_url(url)
        kwargs = asdict(name)
        try:
            self.aws.client.delete_object(**kwargs)
            logger.info(
                f"[AmazonCloudStorage.delete] File deleted successfully | "
                f"{{'project_id': '{self.project_id}', 'bucket': '{_mask(name.Bucket)}', 'key': '{_mask(name.Key)}'}}"
            )
        except ClientError as err:
            logger.error(
                f"[AmazonCloudStorage.delete] AWS delete error | "
                f"{{'project_id': '{self.project_id}', 'bucket': '{_mask(name.Bucket)}', 'key': '{_mask(name.Key)}', 'error': '{str(err)}'}}",
                exc_info=True,
            )
            raise _to_storage_error(err, url) from err


def get_cloud_storage(
    session: Session, project_id: int, timeout: float | None = None
) -> CloudStorage:
    """
    Method to create and configure a cloud storage instance.
    `timeout` (seconds) caps S3 connect/read with no retries; None keeps botocore defaults.
    """
    # Lazy import to avoid a top-level cycle: storage.py is imported from
    # app.services.llm.providers.google_gcp, which itself is wired into the
    # provider registry that app.crud transitively pulls in.
    from app.crud import get_project_by_id

    project = get_project_by_id(session=session, project_id=project_id)
    if not project:
        raise ValueError(f"Invalid project_id: {project_id}")

    storage_path = project.storage_path

    try:
        return AmazonCloudStorage(
            project_id=project_id, storage_path=storage_path, timeout=timeout
        )
    except Exception as err:
        logger.error(
            f"[get_cloud_storage] Failed to initialize storage for project_id={project_id}: {err}",
            exc_info=True,
        )
        raise


GCS_SCOPES = ("https://www.googleapis.com/auth/cloud-platform",)


def build_gcp_sa_credentials(sa_key: dict[str, Any]) -> service_account.Credentials:
    """Build signing-capable SA credentials from a service-account key dict."""
    return service_account.Credentials.from_service_account_info(
        sa_key, scopes=list(GCS_SCOPES)
    )


MAX_AUDIO_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB

_MIME_TO_EXT = {
    "audio/wav": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/ogg": ".ogg",
    "audio/flac": ".flac",
    "audio/webm": ".webm",
    "audio/aac": ".aac",
    "audio/aiff": ".aiff",
}


def upload_audio_to_gcs(
    *,
    bucket_name: str,
    sa_info: dict,
    audio_bytes: bytes | None = None,
    local_path: str | None = None,
    content_type: str | None = None,
    project_id: str | None = None,
    key_prefix: str = "audio",
) -> str:
    """Upload audio to GCS and return its ``gs://bucket/key`` URI.

    Pass exactly one of ``audio_bytes`` or ``local_path``.

    BYOK: caller supplies ``sa_info`` and ``bucket_name``. The returned URI
    plugs directly into Vertex ``fileData.fileUri``.
    """
    if (audio_bytes is None) == (local_path is None):
        raise ValueError("Pass exactly one of audio_bytes or local_path")

    if local_path is not None:
        if not os.path.isfile(local_path):
            raise FileNotFoundError(f"Audio file not found: {local_path}")
        size = os.path.getsize(local_path)
        ext = Path(local_path).suffix or ""
        mime = content_type or mimetypes.guess_type(local_path)[0] or "audio/wav"
    else:
        if not audio_bytes:
            raise ValueError("audio_bytes is empty")
        size = len(audio_bytes)
        mime = content_type or "audio/wav"
        ext = _MIME_TO_EXT.get(mime, "")

    if mime not in _MIME_TO_EXT:
        raise ValueError(
            f"Unsupported content_type '{mime}'. Allowed: "
            f"{', '.join(sorted(_MIME_TO_EXT))}"
        )

    # Sniff the actual bytes — content_type is caller-supplied and spoofable.
    sniff_source = audio_bytes if audio_bytes is not None else local_path
    detected = filetype.guess(sniff_source)
    if detected is None or not detected.mime.startswith("audio/"):
        raise ValueError(
            f"Uploaded content is not a recognised audio file "
            f"(detected={detected.mime if detected else 'unknown'})"
        )

    if size > MAX_AUDIO_UPLOAD_BYTES:
        raise ValueError(
            f"Audio exceeds {MAX_AUDIO_UPLOAD_BYTES // (1024 * 1024)} MB limit "
            f"(got {size / (1024 * 1024):.1f} MB)"
        )

    key = f"{key_prefix}/{uuid4().hex}{ext}"

    try:
        creds = build_gcp_sa_credentials(sa_info)
        client = gcs.Client(
            project=project_id or sa_info.get("project_id"), credentials=creds
        )
        blob = client.bucket(bucket_name).blob(key)
        if local_path is not None:
            blob.upload_from_filename(local_path, content_type=mime)
        else:
            blob.upload_from_string(audio_bytes, content_type=mime)
    except Exception as e:
        logger.error(
            f"[upload_audio_to_gcs] Upload failed | "
            f"bucket={bucket_name}, key={key}, error={e}",
            exc_info=True,
        )
        raise CloudStorageError(f"GCS upload failed: {e}") from e

    uri = f"gs://{bucket_name}/{key}"
    logger.info(
        f"[upload_audio_to_gcs] Uploaded | "
        f"uri={uri}, mime={mime}, size_kb={size / 1024:.1f}"
    )
    return uri
