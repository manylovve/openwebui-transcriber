import json
from hmac import compare_digest
from time import time
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from open_webui.models.chats import Chats
from open_webui.socket.main import get_event_emitter

from .agent import TranscriptionAgent

MODEL_ID = "local_transcriber"
provider = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


def authorized_agent(request: Request) -> TranscriptionAgent:
    agent = TranscriptionAgent()
    supplied = request.headers.get("authorization", "")
    if not agent.token or not compare_digest(supplied.encode(), f"Bearer {agent.token}".encode()):
        raise HTTPException(401, "Требуется ключ локального подключения.")
    return agent


@provider.get("/agent/v1/models")
def models(request: Request):
    authorized_agent(request)
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "name": "Локальный транскрибатор",
                "owned_by": "local",
            }
        ],
    }


@provider.post("/agent/v1/chat/completions")
async def completion(request: Request, body: dict):
    agent = authorized_agent(request)
    if body.get("model") != MODEL_ID:
        raise HTTPException(404, "Модель не найдена.")
    user_id = request.headers.get("x-agent-user", "")
    chat_id = request.headers.get("x-agent-chat", "")
    turn_id = request.headers.get("x-agent-turn", "")
    response_id = request.headers.get("x-agent-response", "")
    task = request.headers.get("x-agent-task", "")

    async def answer():
        if task:
            return "{}"
        if not (user_id and chat_id and turn_id):
            return await agent.respond(user_id, None, "", [])
        chat = await Chats.get_chat_by_id_and_user_id(chat_id, user_id)
        if chat is None:
            return await agent.respond(user_id, None, "", [])
        turn = await Chats.get_message_by_id_and_message_id(chat_id, turn_id)
        if not turn or turn.get("role") != "user":
            return "Отправьте новое сообщение с файлом."
        message = turn.get("content")
        emitter = (
            await get_event_emitter(
                {
                    "user_id": user_id,
                    "chat_id": chat_id,
                    "message_id": response_id,
                }
            )
            if response_id
            else None
        )
        return await agent.respond(
            user_id,
            chat_id,
            message if isinstance(message, str) else "",
            turn.get("files") or [],
            emitter,
        )

    base = {"id": f"chatcmpl-{uuid4().hex}", "model": MODEL_ID, "created": int(time())}
    if not body.get("stream"):
        return {
            **base,
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": await answer()},
                    "finish_reason": "stop",
                }
            ],
        }

    async def stream():
        yield ": Обработка началась\n\n"
        content = await answer()
        for delta, reason in (({"role": "assistant", "content": content}, None), ({}, "stop")):
            chunk = {
                **base,
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
            }
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")
