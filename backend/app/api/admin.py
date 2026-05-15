from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.api.dependencies import Services, get_services
from app.api.schemas import AgentReplyRequest, ManualHandoffRequest
from app.api.serialization import to_jsonable
from app.storage.in_memory import NotFoundError


router = APIRouter(prefix="/api/admin", tags=["admin"])


@router.post("/knowledge/documents")
async def upload_document(
    file: UploadFile = File(...),
    services: Services = Depends(get_services),
) -> dict:
    content = await file.read()
    document = await services.knowledge.ingest_upload(
        filename=file.filename or "document.txt",
        content_type=file.content_type or "application/octet-stream",
        content=content,
    )
    return {"data": to_jsonable(document)}


@router.get("/knowledge/documents")
async def list_documents(services: Services = Depends(get_services)) -> dict:
    return {"data": to_jsonable(services.knowledge.list_documents())}


@router.post("/knowledge/documents/{document_id}/reindex")
async def reindex_document(document_id: str, services: Services = Depends(get_services)) -> dict:
    try:
        document = await services.knowledge.reindex_document(document_id)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"data": to_jsonable(document)}


@router.delete("/knowledge/documents/{document_id}")
async def delete_document(document_id: str, services: Services = Depends(get_services)) -> dict:
    try:
        services.knowledge.delete_document(document_id)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"data": {"deleted": True, "document_id": document_id}}


@router.get("/conversations")
async def list_conversations(services: Services = Depends(get_services)) -> dict:
    return {
        "data": {
            "sessions": to_jsonable(services.chat.list_conversations()),
            "handoffs": to_jsonable(services.store.list_handoffs()),
        }
    }


@router.post("/conversations/{session_id}/handoff")
async def mark_handoff(
    session_id: str,
    payload: ManualHandoffRequest,
    services: Services = Depends(get_services),
) -> dict:
    try:
        ticket = services.chat.mark_handoff(session_id, payload.reason)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"data": to_jsonable(ticket)}


@router.post("/conversations/{session_id}/agent-reply")
async def agent_reply(
    session_id: str,
    payload: AgentReplyRequest,
    services: Services = Depends(get_services),
) -> dict:
    try:
        message = services.chat.agent_reply(session_id, payload.content)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"data": to_jsonable(message)}
