import logging
from pathlib import Path
from typing import Union
from uuid import UUID, uuid4

from fastapi import (
    APIRouter,
    Depends,
    File,
    Query,
    UploadFile,
)
from fastapi import Path as FastPath
from fastapi import HTTPException

from app.api.deps import AuthContextDep, SessionDep
from app.api.permissions import Permission, require_permission
from app.crud import DocumentCrud
from app.models import (
    Document,
    DocumentPublic,
    TransformedDocumentPublic,
    DocumentUploadResponse,
    Message,
)
from app.core.cloud import get_cloud_storage
from app.services.documents.constants import (
    MAX_DOC_SIZE_MB,
    S3_DELETE_TIMEOUT_SECONDS,
)
from app.services.documents.helpers import (
    calculate_file_size,
    validate_upload,
    build_document_schema,
    build_document_schemas,
)
from app.utils import (
    APIResponse,
    load_description,
)


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["Documents"])


@router.get(
    "",
    description=load_description("documents/list.md"),
    response_model=APIResponse[list[Union[DocumentPublic, TransformedDocumentPublic]]],
    dependencies=[Depends(require_permission(Permission.REQUIRE_PROJECT))],
)
def list_docs(
    session: SessionDep,
    current_user: AuthContextDep,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, gt=0, le=100),
    include_url: bool = Query(
        False, description="Include a signed URL to access each document"
    ),
    download: bool = Query(
        False,
        description=(
            "When true the signed URL forces a download under the document's "
            "original filename; when false it opens inline in the browser"
        ),
    ),
) -> APIResponse[list[Union[DocumentPublic, TransformedDocumentPublic]]]:
    crud = DocumentCrud(session, current_user.project_.id)
    documents, has_more = crud.read_many(skip, limit)

    storage = (
        get_cloud_storage(session=session, project_id=current_user.project_.id)
        if include_url and documents
        else None
    )

    results = build_document_schemas(
        documents=documents,
        include_url=include_url,
        storage=storage,
        download=download,
    )
    return APIResponse[
        list[Union[DocumentPublic, TransformedDocumentPublic]]
    ].success_response(results, metadata=dict(has_more=has_more))


@router.post(
    "",
    description=load_description("documents/upload.md"),
    response_model=APIResponse[DocumentUploadResponse],
    dependencies=[Depends(require_permission(Permission.REQUIRE_PROJECT))],
)
async def upload_doc(
    session: SessionDep,
    current_user: AuthContextDep,
    src: UploadFile = File(...),
) -> APIResponse[DocumentUploadResponse]:
    if src.filename is None:
        raise HTTPException(status_code=400, detail="Uploaded file has no filename")

    validate_upload(src=src)

    file_size_kb = calculate_file_size(src)
    file_size_mb = file_size_kb / 1024

    if file_size_mb > MAX_DOC_SIZE_MB:
        logger.warning(
            f"[upload_doc] Document size exceeds limit | "
            f"{{'filename': '{src.filename}', 'size_mb': {round(file_size_mb, 2)}, 'max_size_mb': {MAX_DOC_SIZE_MB}}}"
        )
        raise HTTPException(
            status_code=413,
            detail=f"Document size ({round(file_size_mb, 2)} MB) exceeds the maximum allowed size of {MAX_DOC_SIZE_MB} MB. "
            f"Please upload a smaller file.",
        )

    storage = get_cloud_storage(session=session, project_id=current_user.project_.id)
    document_id = uuid4()
    object_store_url = storage.put(src, Path(str(document_id)))

    crud = DocumentCrud(session, current_user.project_.id)
    document = Document(
        id=document_id,
        fname=src.filename,
        file_size_kb=file_size_kb,
        object_store_url=str(object_store_url),
        project_id=current_user.project_.id,
    )
    source_document = crud.update(document)

    document_schema = DocumentPublic.model_validate(
        source_document, from_attributes=True
    )
    document_schema.signed_url = storage.get_signed_url(
        source_document.object_store_url
    )

    response = DocumentUploadResponse(**document_schema.model_dump())
    return APIResponse[DocumentUploadResponse].success_response(response)


@router.delete(
    "/{doc_id}",
    description=load_description("documents/delete.md"),
    response_model=APIResponse[Message],
    dependencies=[Depends(require_permission(Permission.REQUIRE_PROJECT))],
)
def remove_doc(
    session: SessionDep,
    current_user: AuthContextDep,
    doc_id: UUID = FastPath(description="Document to delete"),
) -> APIResponse[Message]:
    DocumentCrud(session, current_user.project_.id).delete(doc_id)

    return APIResponse[Message].success_response(
        Message(message="Document Deleted Successfully")
    )


@router.delete(
    "/{doc_id}/permanent",
    description=load_description("documents/permanent_delete.md"),
    response_model=APIResponse[Message],
    dependencies=[Depends(require_permission(Permission.REQUIRE_PROJECT))],
)
def permanent_delete_doc(
    session: SessionDep,
    current_user: AuthContextDep,
    doc_id: UUID = FastPath(description="Document to permanently delete"),
) -> APIResponse[Message]:
    d_crud = DocumentCrud(session, current_user.project_.id)
    document = d_crud.read_one(doc_id, include_deleted=True)

    storage = get_cloud_storage(
        session=session,
        project_id=current_user.project_.id,
        timeout=S3_DELETE_TIMEOUT_SECONDS,
    )
    storage.delete(document.object_store_url)
    d_crud.hard_delete(document)

    return APIResponse[Message].success_response(
        Message(message="Document permanently deleted successfully")
    )


@router.get(
    "/{doc_id}",
    description=load_description("documents/info.md"),
    response_model=APIResponse[Union[DocumentPublic, TransformedDocumentPublic]],
    dependencies=[Depends(require_permission(Permission.REQUIRE_PROJECT))],
)
def doc_info(
    session: SessionDep,
    current_user: AuthContextDep,
    doc_id: UUID = FastPath(description="Document to retrieve"),
    include_url: bool = Query(
        False, description="Include a signed URL to access the document"
    ),
    download: bool = Query(
        False,
        description=(
            "When true the signed URL forces a download under the document's "
            "original filename; when false it opens inline in the browser"
        ),
    ),
) -> APIResponse[Union[DocumentPublic, TransformedDocumentPublic]]:
    crud = DocumentCrud(session, current_user.project_.id)
    document = crud.read_one(doc_id)

    storage = (
        get_cloud_storage(session=session, project_id=current_user.project_.id)
        if include_url
        else None
    )

    doc_schema = build_document_schema(
        document=document,
        include_url=include_url,
        storage=storage,
        download=download,
    )

    return APIResponse[
        Union[DocumentPublic, TransformedDocumentPublic]
    ].success_response(doc_schema)
