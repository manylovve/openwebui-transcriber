import json
from hmac import compare_digest
from pathlib import Path
from urllib.parse import quote

import httpx
from fastapi import APIRouter, HTTPException, Request, UploadFile
from fastapi.responses import Response, StreamingResponse

from . import questions
from .exports import report_text, sign_export, subtitle_text, verify_export
from .gemma import GemmaResponseError
from .jobs import Job, JobPausedError
from .media import FORMATS, MAX_BYTES, MediaError
from .schemas import Action, Source
from .utils.markdown import render_plain
from .utils.timecodes import timestamp

router = APIRouter()


def recording_scope(request: Request) -> tuple[str, str]:
    secret = request.app.state.recording_secret
    supplied = request.headers.get("x-transcriber-token", "")
    if not secret or not compare_digest(secret.encode(), supplied.encode()):
        raise HTTPException(403, "Хранение записей недоступно для этого клиента.")
    owner = request.headers.get("x-transcriber-user", "")
    chat = request.headers.get("x-transcriber-chat", "")
    if not owner or not chat:
        raise HTTPException(400, "Нужен сохранённый чат.")
    return owner, chat


def stream_recording_events(iterator):
    return StreamingResponse(
        (json.dumps(event, ensure_ascii=False) + "\n" for event in iterator),
        media_type="application/x-ndjson",
    )


def run_recording(state, scope, record):
    store = state.storage
    identifier = record["id"]
    suffix = record["suffix"]
    job = Job(store, scope, identifier, record["checkpoint"])
    try:
        yield {"status": f"Задание {identifier}", "recording": identifier}
        for event in state.transcriber.process(store.media_path(identifier, suffix), suffix, job):
            result = event.get("result")
            if result is not None:
                if not store.finish(identifier, result):
                    raise JobPausedError
                store.media_path(identifier, suffix).unlink(missing_ok=True)
                event = {"result": {**result, "recording": identifier, "filename": record["name"]}}
            yield event
    except JobPausedError:
        yield {"error": f"Задание приостановлено. /продолжить {identifier}"}
    except MediaError as error:
        if store.transition(scope, identifier, "running", "failed"):
            store.media_path(identifier, suffix).unlink(missing_ok=True)
        yield {"error": str(error)}
    finally:
        for previous in ("running", "cancelling"):
            store.transition(scope, identifier, previous, "paused")
        state.job.release()


@router.post("/recordings")
def upload(request: Request, file: UploadFile):
    scope = recording_scope(request)
    state = request.app.state
    store = state.storage
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in FORMATS:
        raise HTTPException(415, "Поддерживаются WAV, MP3, M4A, MP4 и MKV.")
    if not state.job.acquire(blocking=False):
        raise HTTPException(429, "Транскрибатор занят. Повторите позже.")
    identifier = None
    try:
        identifier = store.create(scope, Path(file.filename).name, suffix)
        with store.media_path(identifier, suffix).open("xb") as output:
            length = 0
            while chunk := file.file.read(1024 * 1024):
                length += len(chunk)
                if length > MAX_BYTES:
                    raise HTTPException(413, "Размер файла превышает 200 МиБ.")
                output.write(chunk)
        return stream_recording_events(run_recording(state, scope, store.get(scope, identifier)))
    except BaseException:
        try:
            if identifier:
                store.transition(scope, identifier, "running", "failed")
                store.delete(scope, identifier)
        finally:
            state.job.release()
        raise


@router.post("/recordings/{identifier}/resume")
def resume(request: Request, identifier: str):
    scope = recording_scope(request)
    state = request.app.state
    if not state.job.acquire(blocking=False):
        raise HTTPException(429, "Транскрибатор занят. Повторите позже.")
    try:
        store = state.storage
        record = store.get(scope, identifier)
        if not record:
            raise HTTPException(404, "Задание не найдено в этом чате.")
        if not store.transition(scope, identifier, "paused", "running"):
            raise HTTPException(409, "Продолжить можно приостановленное задание.")
        return stream_recording_events(run_recording(state, scope, record))
    except BaseException:
        state.job.release()
        raise


@router.post("/recordings/action")
def action(request: Request, command: Action):
    scope = recording_scope(request)
    state = request.app.state
    store = state.storage
    rows = store.listing(scope)
    listed = "\n".join(
        f"- {render_plain(row['name'])} — `{row['id']}` ({row['state']})" for row in rows
    )
    if command.action == "list":
        return {"markdown": listed or "В этом чате пока нет записей."}
    identifier = command.recording
    if not identifier:
        ready = [row for row in rows if row["state"] == "ready"]
        if len(ready) != 1:
            return {
                "markdown": (
                    "Выбери запись по названию и напиши `/вопрос ID | вопрос`.\n\n" + listed
                )
                if ready
                else "В этом чате пока нет завершённых записей."
            }
        identifier = ready[0]["id"]
    record = store.get(scope, identifier)
    if not record:
        raise HTTPException(404, "Запись не найдена в этом чате.")
    if command.action == "cancel":
        if not store.transition(scope, identifier, "running", "cancelling"):
            raise HTTPException(409, "Задание уже остановлено или завершено.")
        return {"markdown": f"Остановлю задание после текущего фрагмента. /продолжить {identifier}"}
    if command.action == "delete":
        if not store.delete(scope, identifier):
            raise HTTPException(409, "Сначала останови задание.")
        return {"markdown": "Сохранённый результат удалён."}
    if record["state"] != "ready":
        raise HTTPException(409, "Запись ещё не готова.")
    result = record["result"]
    if command.action == "segments":
        return {
            "markdown": "\n\n".join(
                f"`{item['id']}` [{timestamp(item['start'])}–{timestamp(item['end'])}] "
                + render_plain(item.get("text") or "Фрагмент не распознан")
                for item in result["segments"]
            )
            or "В этой записи нет речевых фрагментов."
        }
    if command.action == "export":
        if command.target not in {"md", "srt"}:
            raise HTTPException(400, "Выбери формат md или srt.")
        token = sign_export(state.recording_secret, scope, identifier, command.target)
        return {"export": token}
    if not state.job.acquire(blocking=False):
        raise HTTPException(429, "Транскрибатор занят. Повторите позже.")
    try:
        if command.action == "ask":
            return {"markdown": questions.answer(state.transcriber.gemma, result, command.text)}
        return {"markdown": revise(state, scope, record, command)}
    except (httpx.HTTPError, GemmaResponseError) as error:
        raise HTTPException(503, "Gemma временно недоступна.") from error
    finally:
        state.job.release()


def revise(state, scope, record, command):
    result = record["result"]
    text = " ".join(command.text.split())
    if not text:
        raise HTTPException(400, "Напиши новое значение.")
    if command.action == "edit":
        segment = next((item for item in result["segments"] if item["id"] == command.target), None)
        if not segment:
            raise HTTPException(404, "Фрагмент не найден.")
        segment["text"] = text
        segment.pop("error", None)
        interval = f"{timestamp(segment['start'])}–{timestamp(segment['end'])}"
        warning = f"Интервал {interval} не удалось распознать."
        result["warnings"] = [item for item in result["warnings"] if item != warning]
    else:
        if command.target not in {
            str(n) for segment in result["segments"] for n in segment["speakers"]
        }:
            raise HTTPException(404, "Спикер не найден.")
        result["speaker_names"][command.target] = text
    observations = [Source(item["time"], item["text"], True) for item in result["observations"]]
    updated = state.transcriber.render(
        result["segments"],
        observations,
        [
            warning
            for warning in result["warnings"]
            if warning != "Gemma не смогла составить резюме."
        ],
        result["has_audio"],
        result["speaker_names"],
    )
    if "duration" in result:
        updated["duration"] = result["duration"]
    if not state.storage.revise(scope, record["id"], record["version"], updated):
        raise HTTPException(409, "Запись изменилась. Повтори правку.")
    return updated["markdown"]


@router.get("/recordings/download/{token}")
def download(request: Request, token: str):
    state = request.app.state
    verified = verify_export(state.recording_secret, token) if state.recording_secret else None
    if not verified:
        raise HTTPException(404)
    scope, identifier, kind = verified
    record = state.storage.get(scope, identifier)
    if not record or not record["result"]:
        raise HTTPException(404)
    result = record["result"]
    name = Path(record["name"]).stem or "transcript"
    safe_name = (
        "".join(c if c.isalnum() or c in " -_." else "_" for c in name).strip(" .")[:100]
        or "transcript"
    )
    if kind == "md":
        content = report_text(record["name"], result)
    else:
        content = subtitle_text(result)
    filename = quote(safe_name + "." + kind, safe="")
    return Response(
        content,
        media_type="text/markdown" if kind == "md" else "text/plain",
        headers={
            "Content-Disposition": (
                f"attachment; filename=\"transcript.{kind}\"; filename*=UTF-8''{filename}"
            ),
            "Cache-Control": "no-store",
        },
    )
