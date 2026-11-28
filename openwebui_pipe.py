"""
title: Локальный транскрибатор
version: 0.1.0
"""

import json
import os
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from open_webui.models.chats import Chats
from open_webui.models.files import Files


class Pipe:
    def __init__(self):
        self.url = os.getenv("TRANSCRIBER_URL", "http://127.0.0.1:8765").rstrip("/")
        parsed = urlsplit(self.url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "::1", "localhost"}:
            raise ValueError("TRANSCRIBER_URL must use a local HTTP address")

    async def pipe(self, body, __files__, __user__, __metadata__, __event_emitter__=None, __task__=None):
        if __task__:
            return ""
        attachments = (__metadata__.get("user_message") or {}).get("files") or __files__ or []
        chat_id = __metadata__.get("chat_id")
        message_id = __metadata__.get("user_message_id")
        if not attachments and chat_id:
            chat = await Chats.get_chat_by_id_and_user_id(chat_id, __user__["id"])
            if chat:
                messages = chat.chat.get("history", {}).get("messages", {})
                assistant = messages.get(__metadata__.get("message_id"), {})
                parent = messages.get(message_id or assistant.get("parentId"), {})
                attachments = parent.get("files") or []
        file_ids = {
            attachment.get("id") or (attachment.get("file") or {}).get("id")
            for attachment in attachments
        } - {None, ""}
        if len(file_ids) != 1:
            return "Прикрепи один аудио- или видеофайл в формате WAV, MP3, M4A, MP4 или MKV."
        file_id = next(iter(file_ids))
        record = await Files.get_file_by_id_and_user_id(file_id, __user__["id"])
        if not record or not record.path or not Path(record.path).is_file():
            return "Не удалось открыть исходный файл. Загрузи его заново."
        if __event_emitter__:
            await __event_emitter__({
                "type": "status",
                "data": {"description": "Обрабатываю запись локально", "done": False},
            })
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(10800, connect=5), trust_env=False) as client:
                with Path(record.path).open("rb") as source:
                    async with client.stream(
                        "POST", self.url + "/transcribe/events",
                        files={"file": (record.filename, source, "application/octet-stream")},
                    ) as response:
                        response.raise_for_status()
                        async for line in response.aiter_lines():
                            if not line:
                                continue
                            event = json.loads(line)
                            if "result" in event:
                                return event["result"]["markdown"]
                            if "error" in event:
                                return event["error"]
                            if "status" in event and __event_emitter__:
                                await __event_emitter__({
                                    "type": "status",
                                    "data": {"description": event["status"], "done": False},
                                })
            return "Локальный сервис завершил запрос без результата."
        except (OSError, httpx.HTTPError, json.JSONDecodeError):
            return "Локальный сервис транскрибации недоступен или обработка прервалась."
        finally:
            if __event_emitter__:
                await __event_emitter__({
                    "type": "status",
                    "data": {"description": "Обработка завершена", "done": True},
                })
