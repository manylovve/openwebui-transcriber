import json
import os
import shutil
import subprocess

import numpy as np

RATE = 16000
MAX_BYTES = 200 * 1024 * 1024
MAX_SECONDS = 7200
FORMATS = {
    ".wav": "wav",
    ".mp3": "mp3",
    ".m4a": "mov",
    ".mp4": "mov",
    ".mkv": "matroska",
}
VIDEO = {".mp4", ".mkv"}


class MediaError(Exception):
    pass


class Media:
    def __init__(self):
        self.ffmpeg = shutil.which(os.getenv("FFMPEG", "ffmpeg"))
        self.ffprobe = shutil.which(os.getenv("FFPROBE", "ffprobe"))
        if not (self.ffmpeg and self.ffprobe):
            raise RuntimeError("FFmpeg and FFprobe are required")

    def inspect(self, media, demuxer):
        args = [
            self.ffprobe,
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-f",
            demuxer,
            "-show_entries",
            "stream=codec_type:format=duration",
            "-of",
            "json",
            str(media),
        ]
        try:
            result = subprocess.run(args, check=True, capture_output=True, timeout=45)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            raise MediaError(
                "Файл повреждён или его формат не поддерживается. "
                "Проверьте, открывается ли файл, и загрузите рабочую копию."
            ) from error
        info = json.loads(result.stdout)
        duration = info.get("format", {}).get("duration")
        duration = float(duration) if duration not in (None, "N/A") else 0
        if duration > MAX_SECONDS:
            raise MediaError("Длительность записи превышает 2 часа.")
        return {stream.get("codec_type") for stream in info.get("streams", [])}, duration

    def decode(self, media, demuxer):
        args = [
            self.ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-protocol_whitelist",
            "file,pipe",
            "-f",
            demuxer,
            "-i",
            str(media),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            str(RATE),
        ]
        if demuxer in {"mov", "matroska"}:
            # Keep PCM samples on the media timeline across audio packet gaps and overlaps.
            args += ["-af", f"aresample={RATE}:async=1:first_pts=0:min_hard_comp=0.001"]
        args += ["-t", str(MAX_SECONDS + 1), "-f", "s16le", "pipe:1"]
        try:
            result = subprocess.run(args, check=True, capture_output=True, timeout=180)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            raise MediaError("Не удалось прочитать аудиодорожку.") from error
        samples = np.frombuffer(result.stdout, dtype="<i2")
        if len(samples) > RATE * MAX_SECONDS:
            raise MediaError("Длительность записи превышает 2 часа.")
        return samples
