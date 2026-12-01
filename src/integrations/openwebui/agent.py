import html
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from open_webui.models.files import Files


class TranscriptionAgent:
    def __init__(self):
        self.url = os.getenv("TRANSCRIBER_URL", "http://127.0.0.1:8765").rstrip("/")
        parsed = urlsplit(self.url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "::1", "localhost"}:
            raise ValueError("TRANSCRIBER_URL must use a local HTTP address")
        token_file = os.getenv("TRANSCRIBER_TOKEN_FILE")
        self.token = (
            Path(token_file).read_text(encoding="utf-8").strip()
            if token_file
            else os.getenv("TRANSCRIBER_TOKEN")
        )

    async def respond(self, user_id, chat_id, user_message, attachments, emitter=None):
        user_message = user_message.strip()
        headers = (
            {
                "X-Transcriber-Token": self.token,
                "X-Transcriber-User": user_id,
                "X-Transcriber-Chat": chat_id,
            }
            if self.token and chat_id
            else {}
        )
        if headers and user_message.startswith("/"):
            return await self.command(user_message, headers, emitter)
        file_ids = {
            attachment.get("id") or (attachment.get("file") or {}).get("id")
            for attachment in attachments
        } - {None, ""}
        if not file_ids and headers and user_message:
            return await self.command(user_message, headers, emitter)
        if len(file_ids) != 1:
            return (
                "Прикрепите один файл WAV, MP3, M4A, MP4 или MKV в сохранённом чате. "
                f"Для обработки без чата откройте [Swagger]({self.url}/docs)."
            )
        file_id = next(iter(file_ids))
        record = await Files.get_file_by_id_and_user_id(file_id, user_id)
        if not record or not record.path or not Path(record.path).is_file():
            return "Не удалось открыть исходный файл. Загрузи его заново."
        if emitter:
            await emitter(
                {
                    "type": "status",
                    "data": {"description": "Обрабатываю запись локально", "done": False},
                }
            )
        completed = False
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(10800, connect=5), trust_env=False
            ) as client:
                with Path(record.path).open("rb") as source:
                    async with client.stream(
                        "POST",
                        self.url + ("/recordings" if headers else "/transcribe/events"),
                        headers=headers,
                        files={"file": (record.filename, source, "application/octet-stream")},
                    ) as response:
                        if response.is_error:
                            await response.aread()
                            return self.error(response)
                        async for line in response.aiter_lines():
                            if not line:
                                continue
                            event = json.loads(line)
                            if "result" in event:
                                result = event["result"]
                                identifier = result.get("recording")
                                completed = True
                                if identifier:
                                    return await self.result_with_downloads(
                                        client, result, identifier, record.filename, headers
                                    )
                                return (
                                    result["markdown"]
                                    + "\n\nЧтобы сохранить отчёт, скопируйте ответ "
                                    "или используйте сохранённый чат."
                                )
                            if "error" in event:
                                return event["error"]
                            if "status" in event and emitter:
                                await emitter(
                                    {
                                        "type": "status",
                                        "data": {"description": event["status"], "done": False},
                                    }
                                )
            return "Локальный сервис завершил запрос без результата."
        except (OSError, httpx.HTTPError, json.JSONDecodeError):
            return "Локальный сервис транскрибации недоступен или обработка прервалась."
        finally:
            if emitter:
                await emitter(
                    {
                        "type": "status",
                        "data": {
                            "description": "Обработка завершена"
                            if completed
                            else "Обработка остановлена",
                            "done": True,
                        },
                    }
                )

    async def result_with_downloads(self, client, result, identifier, filename, headers):
        links = []
        for kind, label in (("md", "Скачать отчёт (.md)"), ("srt", "Скачать субтитры (.srt)")):
            try:
                response = await client.post(
                    self.url + "/recordings/action",
                    headers=headers,
                    json={"action": "export", "recording": identifier, "target": kind},
                )
                response.raise_for_status()
                token = response.json()["export"]
                links.append(f"[{label}]({self.url}/recordings/download/{token})")
            except (httpx.HTTPError, KeyError, ValueError):
                pass
        name = html.escape(filename, quote=False).replace("[", "\\[").replace("]", "\\]")
        footer = " · ".join(links) if links else "Скачать отчёт можно командой /экспорт."
        return (
            f"**Файл:** {name}\n\n{result['markdown']}\n\n{footer}"
            "\n\nМожно задать вопрос по записи."
        )

    async def command(self, message, headers, emitter):
        name, _, args = message.partition(" ")
        commands = {
            "/записи": "list",
            "/вопрос": "ask",
            "/фрагменты": "segments",
            "/правка": "edit",
            "/спикер": "rename",
            "/экспорт": "export",
            "/отмена": "cancel",
            "/удалить": "delete",
            "/продолжить": "resume",
        }
        action = commands.get(name)
        data = {"action": action or "ask"}
        if action in {"edit", "rename"}:
            prefix, separator, value = args.partition("|")
            fields = prefix.split()
            if not separator or len(fields) != 2 or not value.strip():
                return (
                    f"Формат команды `{name} ID_записи "
                    "ID_фрагмента_или_номер_спикера | новый текст`."
                )
            data.update(recording=fields[0], target=fields[1], text=value.strip())
        elif action == "export":
            fields = args.split()
            if len(fields) != 2:
                return "Формат команды `/экспорт ID_записи md` или `/экспорт ID_записи srt`."
            data.update(recording=fields[0], target=fields[1])
        elif action == "ask":
            identifier, separator, question = args.partition("|")
            if not separator or not identifier.strip() or not question.strip():
                return "Формат команды `/вопрос ID_записи | вопрос`."
            data.update(recording=identifier.strip(), text=question.strip())
        elif action in {"segments", "delete", "cancel", "resume"}:
            identifier = args.strip()
            if len(identifier) != 32 or any(char not in "0123456789abcdef" for char in identifier):
                return f"Формат команды `{name} ID_записи`."
            data["recording"] = identifier
        elif action is None:
            data["text"] = message
        completed = False
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(10800, connect=5), trust_env=False, headers=headers
            ) as client:
                if action == "resume":
                    async with client.stream(
                        "POST", f"{self.url}/recordings/{identifier}/resume"
                    ) as response:
                        if response.is_error:
                            await response.aread()
                            return self.error(response)
                        async for line in response.aiter_lines():
                            if not line:
                                continue
                            event = json.loads(line)
                            if "result" in event:
                                result = event["result"]
                                completed = True
                                return await self.result_with_downloads(
                                    client,
                                    result,
                                    identifier,
                                    result.get("filename", "Запись"),
                                    headers,
                                )
                            if "error" in event:
                                return event["error"]
                            if emitter and "status" in event:
                                await emitter(
                                    {
                                        "type": "status",
                                        "data": {"description": event["status"], "done": False},
                                    }
                                )
                    return "Обработка завершилась без результата."
                response = await client.post(self.url + "/recordings/action", json=data)
                if response.is_error:
                    return self.error(response)
                result = response.json()
                if "export" in result:
                    url = f"{self.url}/recordings/download/{result['export']}"
                    return f"[Скачать {data['target'].upper()}]({url})"
                return result["markdown"]
        except (httpx.HTTPError, ValueError):
            return "Локальный сервис транскрибации недоступен."
        finally:
            if action == "resume" and emitter:
                description = "Обработка завершена" if completed else "Обработка остановлена"
                await emitter(
                    {"type": "status", "data": {"description": description, "done": True}}
                )

    @staticmethod
    def error(response):
        try:
            detail = response.json().get("detail")
            if isinstance(detail, str):
                return detail
        except ValueError:
            pass
        return "Локальный сервис не смог выполнить запрос."
