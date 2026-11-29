import json
import os
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from .media import FORMATS, MAX_BYTES, MediaError
from .pipeline import Transcriber
from .recordings import router
from .storage import Storage


@asynccontextmanager
async def lifespan(app):
    app.state.transcriber = Transcriber()
    app.state.job = threading.Lock()
    app.state.recording_secret = os.getenv("TRANSCRIBER_TOKEN", "")
    app.state.storage = Storage(os.getenv("TRANSCRIBER_DATA_DIR", "transcriber-data")) if app.state.recording_secret else None
    try:
        yield
    finally:
        app.state.transcriber.gemma.client.close()


app = FastAPI(lifespan=lifespan)
app.include_router(router)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/transcribe")
def transcribe(file: UploadFile):
    result = None
    for event in process_upload(file):
        if "result" in event:
            result = event["result"]
    return result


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
