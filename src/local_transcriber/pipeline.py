import base64
import subprocess

import httpx

from .diarization import Diarization, speaker_label, speech_windows
from .gemma import Gemma, GemmaResponseError
from .media import FORMATS, RATE, VIDEO, Media, MediaError
from .schemas import Source
from .summaries import Summaries
from .utils.markdown import render_plain
from .utils.timecodes import timestamp

ASR_CONTEXT_SAMPLES = RATE // 8


class Transcriber:
    def __init__(self):
        self.gemma = Gemma()
        self.media = Media()
        self.diarization = Diarization()
        self.summaries = Summaries(self.gemma)

    def transcript(self, samples, turns, job=None):
        segments = []
        windows = speech_windows(turns, len(samples))
        total = sum((stop - start + 29 * RATE - 1) // (29 * RATE) for start, stop, _ in windows)
        completed = 0
        for index, (start, stop, speakers) in enumerate(windows):
            previous_end = windows[index - 1][1] if index else 0
            next_start = windows[index + 1][0] if index + 1 < len(windows) else len(samples)
            context_start = max(previous_end, start - ASR_CONTEXT_SAMPLES)
            context_end = min(next_start, stop + ASR_CONTEXT_SAMPLES)
            for offset in range(start, stop, 29 * RATE):
                completed += 1
                end = min(offset + 29 * RATE, stop)
                segment = {
                    "start": offset / RATE,
                    "end": end / RATE,
                    "speaker": speakers[0] if len(speakers) == 1 else None,
                    "speakers": speakers,
                    "overlap": len(speakers) > 1,
                }
                key = f"{offset}:{end}:{speakers}"
                if job:
                    job.check()
                    if key in job.checkpoint:
                        cached = job.checkpoint[key]
                        if cached.get("text") or cached.get("error"):
                            segments.append(cached)
                        continue
                segment["id"] = f"s{offset}"
                try:
                    audio_start = context_start if offset == start else offset
                    audio_end = context_end if end == stop else end
                    segment["text"] = self.gemma.transcribe(samples[audio_start:audio_end])
                except (httpx.HTTPError, GemmaResponseError):
                    segment["error"] = True
                if job and not segment.get("error"):
                    job.save(key, segment)
                if segment.get("text") or segment.get("error"):
                    segments.append(segment)
                if job:
                    yield {"status": f"Распознавание речи {completed}/{total}"}
        return segments

    def observe_frames(self, media, demuxer, duration):
        count = min(12, max(1, int(duration / 30) + 1))
        observations = []
        missed = 0
        for index in range(count):
            seconds = duration * (index + 0.5) / count
            args = [
                self.media.ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-protocol_whitelist",
                "file,pipe",
                "-ss",
                str(seconds),
                "-f",
                demuxer,
                "-i",
                str(media),
                "-map",
                "0:v:0",
                "-frames:v",
                "1",
                "-vf",
                "scale=768:768:force_original_aspect_ratio=decrease",
                "-f",
                "image2pipe",
                "-c:v",
                "mjpeg",
                "pipe:1",
            ]
            try:
                frame = subprocess.run(args, check=True, capture_output=True, timeout=45)
                if not frame.stdout:
                    missed += 1
                    continue
                content = base64.b64encode(frame.stdout).decode("ascii")
                observation = self.gemma.ask(
                    [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{content}"},
                        },
                        {
                            "type": "text",
                            "text": (
                                "Одним или двумя предложениями по-русски передай читаемый текст "
                                "и важные видимые детали. Описывай только то, что видно."
                            ),
                        },
                    ],
                    250,
                )
                if observation:
                    time = timestamp(seconds)
                    previous = observations[-1] if observations else None
                    if previous and " ".join(previous.text.casefold().split()) == " ".join(
                        observation.casefold().split()
                    ):
                        start = previous.time.split("–", 1)[0]
                        observations[-1] = Source(f"{start}–{time}", previous.text, visual=True)
                    else:
                        observations.append(Source(time, observation, visual=True))
            except (httpx.HTTPError, GemmaResponseError, subprocess.SubprocessError):
                missed += 1
        return observations, missed

    def process(self, media, suffix, job=None):
        yield {"status": "Проверяю медиафайл"}
        demuxer = FORMATS[suffix]
        streams, duration = self.media.inspect(media, demuxer)
        is_video = suffix in VIDEO and "video" in streams
        if "audio" not in streams and not is_video:
            raise MediaError("В файле нет звуковой дорожки.")
        segments = []
        warnings = []
        if "audio" in streams:
            yield {"status": "Извлекаю аудио и определяю спикеров"}
            samples = self.media.decode(media, demuxer)
            if duration > 0:
                samples = samples[: int(duration * RATE)]
            turns = self.diarization.speech(samples)
            if turns:
                yield {"status": "Распознаю речь с помощью Gemma"}
                segments = yield from self.transcript(samples, turns, job)
        observations = []
        if is_video:
            yield {"status": "Анализирую кадры видео"}
            if job:
                job.check()
            observations, missed = self.observe_frames(media, demuxer, duration)
            if job:
                job.check()
            if missed:
                warnings.append("Часть визуального анализа недоступна.")
        if job:
            job.check()
        if segments or observations:
            yield {"status": "Составляю резюме"}
        result = self.render(segments, observations, warnings, "audio" in streams)
        result["duration"] = duration
        yield {"result": result}

    def render(self, segments, observations, warnings, has_audio, speaker_names=None):
        warnings = list(warnings)
        speaker_names = speaker_names or {}
        lines = []
        speech_sources = []
        for segment in segments:
            interval = f"{timestamp(segment['start'])}–{timestamp(segment['end'])}"
            label = speaker_label(segment["speakers"])
            if speaker_names:
                label = ", ".join(
                    speaker_names.get(str(number), f"Спикер {number}")
                    for number in segment["speakers"]
                )
                if segment["overlap"]:
                    label += " (перекрытие голосов)"
            if "text" in segment:
                lines.append(
                    f"[{interval}] {render_plain(label)} — {render_plain(segment['text'])}"
                )
                speech_sources.append(Source(interval, f"{label} — {segment['text']}"))
            else:
                warning = f"Интервал {interval} не удалось распознать."
                if warning not in warnings:
                    warnings.append(warning)
        summary = ""
        if lines or observations:
            try:
                summary = self.summaries.summarize(speech_sources + observations)
            except (httpx.HTTPError, GemmaResponseError):
                pass
            if not summary:
                warnings.append("Gemma не смогла составить резюме.")
        parts = []
        if summary:
            parts.append("## Резюме\n\n" + summary)
        if lines:
            parts.append("## Расшифровка\n\n" + "\n\n".join(lines))
        elif not segments:
            parts.append(
                "В записи не обнаружена речь." if has_audio else "В видео нет звуковой дорожки."
            )
        if observations:
            parts.append(
                "## Наблюдения по кадрам\n\n"
                + "\n\n".join(
                    f"[{source.time}] Кадр — {render_plain(source.text)}" for source in observations
                )
            )
        parts.extend(warnings)
        return {
            "markdown": "\n\n".join(parts),
            "segments": segments,
            "warnings": warnings,
            "observations": [
                {"id": f"v{index}", "time": item.time, "text": item.text}
                for index, item in enumerate(observations, 1)
            ],
            "has_audio": has_audio,
            "speaker_names": speaker_names,
        }
