import logging
from typing import Iterable, Union

from fastapi import HTTPException, UploadFile

from app.core.cloud.storage import CloudStorage
from app.services.documents.formats import get_file_format
from app.services.documents.validator import (
    DocumentValidationError,
    validate_document_content,
)
from app.models import (
    Document,
    DocumentPublic,
    TransformedDocumentPublic,
)


logger = logging.getLogger(__name__)


def validate_upload(*, src: UploadFile) -> str:
    """
    Full pre-storage gate: extension validation plus a content sanity check.
    Returns the source format.

    Raises: HTTPException(422) on an unreadable source format, 400 on other
    client errors.
    """
    if src.filename is None:
        raise HTTPException(status_code=400, detail="Uploaded file has no filename")

    try:
        source_format = get_file_format(src.filename)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    try:
        validate_document_content(file=src, source_format=source_format)
    except DocumentValidationError as e:
        logger.warning(
            f"[validate_upload] Document failed sanity check | "
            f"filename: {e.filename} | format: {source_format} | reason: {e.reason}"
        )
        raise HTTPException(status_code=400, detail=e.client_message)

    return source_format


def calculate_file_size(file: UploadFile) -> float:
    """
    Calculate the size of an uploaded file in kilobytes.

    Args:
        file: The uploaded file from FastAPI

    Returns:
        The size of the file in kilobytes (KB) as a whole number
    """
    if file.size:
        return round(file.size / 1024)

    file.file.seek(0, 2)
    size_bytes = file.file.tell()
    file.file.seek(0)

    return round(size_bytes / 1024)


PublicDoc = Union[DocumentPublic, TransformedDocumentPublic]


def _to_public_schema(doc: Document) -> PublicDoc:
    if doc.source_document_id is None:
        return DocumentPublic.model_validate(doc, from_attributes=True)
    return TransformedDocumentPublic.model_validate(doc, from_attributes=True)


def _signed_url(document: Document, storage: CloudStorage, download: bool) -> str:
    """
    One URL, two behaviours: with ``download`` the link carries a
    Content-Disposition that forces a save under the original filename, without
    it the link is bare so browsers render it inline (iframe previews).
    """
    filename = document.fname if download else None
    return storage.get_signed_url(document.object_store_url, filename=filename)


def build_document_schema(
    *,
    document: Document,
    include_url: bool,
    storage: CloudStorage | None,
    download: bool = False,
) -> PublicDoc:
    schema = _to_public_schema(document)
    if include_url and storage:
        schema.signed_url = _signed_url(document, storage, download)
    return schema


def build_document_schemas(
    *,
    documents: Iterable[Document],
    include_url: bool,
    storage: CloudStorage | None,
    download: bool = False,
) -> list[PublicDoc]:
    out: list[PublicDoc] = []
    for doc in documents:
        schema = _to_public_schema(doc)
        if include_url and storage:
            schema.signed_url = _signed_url(doc, storage, download)
        out.append(schema)
    return out
