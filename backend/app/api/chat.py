from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.api.dependencies import Services, get_services
from app.api.schemas import ChatMessageRequest, CreateSessionRequest, FeedbackRequest
from app.api.serialization import to_jsonable
from app.storage.in_memory import NotFoundError


router = APIRouter(prefix="/api/chat", tags=["chat"])


@router.post("/sessions")
async def create_session(
    payload: CreateSessionRequest,
    services: Services = Depends(get_services),
) -> dict:
    session = services.chat.create_session(payload.visitor_id)
    return {"data": to_jsonable(session)}


@router.get("/sessions/{session_id}/messages")
async def list_messages(session_id: str, services: Services = Depends(get_services)) -> dict:
    try:
        messages = services.chat.get_messages(session_id)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"data": to_jsonable(messages)}


@router.post("/sessions/{session_id}/messages")
async def send_message(
    session_id: str,
    payload: ChatMessageRequest,
    services: Services = Depends(get_services),
):
    if payload.stream:
        return StreamingResponse(
            services.chat.stream_user_message(session_id, payload.content),
            media_type="text/event-stream",
        )
    try:
        response = await services.chat.send_user_message(session_id, payload.content)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"data": to_jsonable(response)}


@router.post("/sessions/{session_id}/feedback")
async def submit_feedback(
    session_id: str,
    payload: FeedbackRequest,
    services: Services = Depends(get_services),
) -> dict:
    try:
        feedback = services.evaluation.submit_feedback(
            session_id=session_id,
            message_id=payload.message_id,
            rating=payload.rating,
            comment=payload.comment,
        )
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"data": to_jsonable(feedback)}
