import json
import os
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, Response, StreamingResponse

from .exports import report_text, subtitle_text
from .media import FORMATS, MAX_BYTES, MediaError
from .pipeline import Transcriber
from .recordings import router
from .schemas import TranscriptionResult
from .storage import Storage


@asynccontextmanager
async def lifespan(app):
    app.state.transcriber = Transcriber()
    app.state.job = threading.Lock()
    app.state.recording_secret = os.getenv("TRANSCRIBER_TOKEN", "")
    app.state.storage = (
        Storage(os.getenv("TRANSCRIBER_DATA_DIR", "transcriber-data"))
        if app.state.recording_secret
        else None
    )
    try:
        yield
    finally:
        app.state.transcriber.gemma.client.close()


app = FastAPI(title="Локальный транскрибатор", lifespan=lifespan, docs_url=None, redoc_url=None)
app.include_router(router)


@app.get("/docs", include_in_schema=False)
def swagger():
    assets = os.getenv("SWAGGER_ASSETS_DIR")
    options = (
        {
            "swagger_js_url": "./docs/assets/swagger-ui-bundle.js",
            "swagger_css_url": "./docs/assets/swagger-ui.css",
        }
        if assets
        else {}
    )
    return get_swagger_ui_html(
        openapi_url="./openapi.json",
        title=f"{app.title} — Swagger UI",
        swagger_favicon_url="data:,",
        **options,
    )


@app.get("/docs/assets/{name}", include_in_schema=False)
def swagger_asset(name: Literal["swagger-ui-bundle.js", "swagger-ui.css"]):
    assets = os.getenv("SWAGGER_ASSETS_DIR")
    if not assets:
        raise HTTPException(404)
    path = Path(assets) / name
    if not path.is_file():
        raise HTTPException(404)
    media_type = "text/javascript" if name.endswith(".js") else "text/css"
    return FileResponse(path, media_type=media_type)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post(
    "/transcribe",
    summary="Загрузить аудио или видео",
    response_model=TranscriptionResult,
    response_model_exclude_unset=True,
    responses={
        200: {"content": {"text/markdown": {}, "application/x-subrip": {}}},
        413: {"description": "Файл слишком большой"},
        415: {"description": "Формат файла не поддерживается"},
        429: {"description": "Сервис занят"},
    },
)
def transcribe(file: UploadFile, format: Literal["json", "md", "srt"] = "json"):
    result = None
    for event in process_upload(file):
        if "result" in event:
            result = event["result"]
    if result is None:
        raise HTTPException(500, "Сервис завершил обработку без результата.")
    if format == "json":
        return result
    name = Path(file.filename or "recording").name
    content = report_text(name, result) if format == "md" else subtitle_text(result)
    media_type = "text/markdown" if format == "md" else "application/x-subrip"
    filename = quote(f"{Path(name).stem}.{format}", safe="")
    return Response(
        content,
        media_type=media_type,
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{filename}",
        },
    )


@app.post("/transcribe/events")
def transcribe_events(file: UploadFile):
    def stream():
        try:
            for event in process_upload(file):
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except HTTPException as error:
            yield json.dumps({"error": error.detail}, ensure_ascii=False) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


def process_upload(file):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in FORMATS:
        raise HTTPException(415, "Поддерживаются WAV, MP3, M4A, MP4 и MKV.")
    if not app.state.job.acquire(blocking=False):
        raise HTTPException(429, "Транскрибатор уже обрабатывает файл. Повторите позже.")
    try:
        with tempfile.TemporaryDirectory(prefix="transcriber-") as directory:
            media = Path(directory) / f"input{suffix}"
            with media.open("wb") as output:
                length = 0
                while chunk := file.file.read(1024 * 1024):
                    length += len(chunk)
                    if length > MAX_BYTES:
                        raise HTTPException(413, "Размер файла превышает 200 МиБ.")
                    output.write(chunk)
            yield from app.state.transcriber.process(media, suffix)
    except MediaError as error:
        raise HTTPException(422, str(error)) from error
    finally:
        app.state.job.release()
