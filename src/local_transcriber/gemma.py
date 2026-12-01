import base64
import io
import os
import wave
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from .media import RATE


class GemmaResponseError(Exception):
    pass


def wav_content(samples):
    audio = io.BytesIO()
    with wave.open(audio, "wb") as output:
        output.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        output.writeframes(samples.tobytes())
    return base64.b64encode(audio.getvalue()).decode("ascii")


class Gemma:
    def __init__(self):
        self.base_url = os.environ["GEMMA_BASE_URL"].rstrip("/")
        parsed = urlsplit(self.base_url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "::1", "localhost"}:
            raise ValueError("GEMMA_BASE_URL must use a local HTTP address")
        self.model = os.environ["GEMMA_MODEL"]
        key_file = os.getenv("GEMMA_API_KEY_FILE")
        headers = {}
        if key_file:
            key = Path(key_file).read_text(encoding="utf-8").strip()
            headers["Authorization"] = f"Bearer {key}"
        self.client = httpx.Client(headers=headers, timeout=120, trust_env=False)

    def ask(self, content, tokens, response_format=None):
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": content}],
        }
        if response_format is not None:
            payload["response_format"] = response_format
        response = self.client.post(f"{self.base_url}/chat/completions", json=payload)
        response.raise_for_status()
        try:
            choice = response.json()["choices"][0]
            answer = choice["message"]["content"] or ""
            if choice.get("finish_reason") == "length" or not isinstance(answer, str):
                raise GemmaResponseError("Incomplete or invalid model response")
            return answer.strip()
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise GemmaResponseError("Invalid model response") from error

    def transcribe(self, samples):
        return self.ask(
            [
                {
                    "type": "input_audio",
                    "input_audio": {"format": "wav", "data": wav_content(samples)},
                },
                {
                    "type": "text",
                    "text": (
                        "Дословно транскрибируй русскую речь. Верни только текст речи. "
                        "Если речи нет, верни пустой ответ."
                    ),
                },
            ],
            350,
        )
