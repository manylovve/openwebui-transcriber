from urllib.parse import parse_qsl, urlencode

from open_webui.main import app as webui

from .provider import provider


async def app(scope, receive, send):
    if scope["type"] == "http" and scope["path"].startswith("/agent/v1/"):
        await provider(scope, receive, send)
        return
    if (
        scope["type"] == "http"
        and scope["method"] == "POST"
        and scope["path"].rstrip("/") == "/api/v1/files"
    ):
        params = parse_qsl(scope["query_string"].decode("ascii"), keep_blank_values=True)
        params = [(key, value) for key, value in params if key != "process"]
        params.append(("process", "false"))
        scope = {**scope, "query_string": urlencode(params).encode("ascii")}
    await webui(scope, receive, send)
