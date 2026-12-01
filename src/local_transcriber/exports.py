import json
import time
from base64 import urlsafe_b64decode, urlsafe_b64encode
from hashlib import sha256
from hmac import compare_digest, digest

from .utils.markdown import render_plain
from .utils.timecodes import timestamp


def report_text(name, result):
    duration = timestamp(result["duration"]) if result.get("duration") else "неизвестна"
    return f"# {render_plain(name)}\n\nДлительность: {duration}\n\n{result['markdown']}\n"


def subtitle_text(result):
    cues = []
    for segment in result["segments"]:
        if not segment.get("text"):
            continue
        start = timestamp(segment["start"]).replace(".", ",")
        end = timestamp(segment["end"]).replace(".", ",")
        labels = ", ".join(
            result["speaker_names"].get(str(n), f"Спикер {n}") for n in segment["speakers"]
        )
        # Remove styling and embedded cue boundaries from user-edited text.
        text = " ".join(segment["text"].split()).replace("<", "‹").replace(">", "›")
        labels = labels.replace("<", "‹").replace(">", "›")
        cues.append(f"{len(cues) + 1}\n{start} --> {end}\n{labels}: {text}")
    return "\n\n".join(cues) + ("\n" if cues else "")


def sign_export(secret, scope, identifier, kind):
    payload = urlsafe_b64encode(
        json.dumps([*scope, identifier, kind, int(time.time()) + 900]).encode()
    )
    signature = digest(secret.encode(), payload, sha256).hex()
    return payload.decode().rstrip("=") + "." + signature


def verify_export(secret, token):
    try:
        encoded, signature = token.split(".", 1)
        payload = (encoded + "=" * (-len(encoded) % 4)).encode()
        if not compare_digest(digest(secret.encode(), payload, sha256).hex(), signature):
            return None
        owner, chat, identifier, kind, expiration = json.loads(urlsafe_b64decode(payload))
        if expiration >= time.time() and kind in {"md", "srt"}:
            return (owner, chat), identifier, kind
    except (ValueError, TypeError):
        pass
    return None
