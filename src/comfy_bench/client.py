"""HTTP client for the documented local ComfyUI routes.

Talks only to the URL it was given. Proxy environment variables are ignored
so a local benchmark is not sent anywhere else. Redirects are not followed.
"""

from __future__ import annotations

import json
import ssl
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from comfy_bench.errors import ComfyBenchError
from comfy_bench.privacy import safe_error_message
from comfy_bench.ws import WebSocketClient

_USER_AGENT = "comfy-bench/0.1.0"


@dataclass(frozen=True)
class ServerTarget:
    base: str
    secure: bool
    host_header: str
    origin: str
    hostname: str

    def http_url(self, path: str) -> str:
        return self.base.rstrip("/") + "/" + path.lstrip("/")

    def ws_url(self, client_id: str) -> str:
        scheme = "wss" if self.secure else "ws"
        rest = self.base.split("://", 1)[1]
        query = urllib.parse.urlencode({"clientId": client_id})
        return f"{scheme}://{rest.rstrip('/')}/ws?{query}"


def parse_server_url(url: str) -> ServerTarget:
    parsed = urllib.parse.urlsplit(url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise ComfyBenchError("the server URL must start with http:// or https://")
    if parsed.username or parsed.password:
        raise ComfyBenchError("the server URL must not include a username or password")
    if parsed.query or parsed.fragment:
        raise ComfyBenchError("the server URL must not include a query or fragment")
    if not parsed.hostname or not parsed.netloc:
        raise ComfyBenchError("the server URL is missing a host")
    base = f"{parsed.scheme}://{parsed.netloc}"
    if parsed.path and parsed.path != "/":
        base = base + parsed.path.rstrip("/")
    secure = parsed.scheme == "https"
    origin_scheme = "https" if secure else "http"
    return ServerTarget(
        base=base,
        secure=secure,
        host_header=parsed.netloc,
        origin=f"{origin_scheme}://{parsed.netloc}",
        hostname=parsed.hostname,
    )


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ARG002
        raise ComfyBenchError(f"the server returned HTTP {code}; redirects are not followed")


class ComfyClient:
    def __init__(self, url: str, *, timeout: float = 30) -> None:
        self.target = parse_server_url(url)
        self.timeout = timeout
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _NoRedirect(),
        )

    def close(self) -> None:
        self._opener.close()

    def system_stats(self, *, timeout: float | None = None) -> dict:
        return self.get_json("/system_stats", timeout=timeout)

    def object_info(self, node_class: str, *, timeout: float | None = None) -> dict:
        quoted = urllib.parse.quote(node_class, safe="")
        return self.get_json(f"/object_info/{quoted}", timeout=timeout)

    def queue(self, *, timeout: float | None = None) -> dict:
        return self.get_json("/queue", timeout=timeout)

    def history(self, prompt_id: str, *, timeout: float | None = None) -> dict:
        quoted = urllib.parse.quote(prompt_id, safe="")
        return self.get_json(f"/history/{quoted}", timeout=timeout)

    def submit(self, prompt: dict, client_id: str, *, timeout: float | None = None) -> dict:
        body = {
            "prompt": prompt,
            "client_id": client_id,
            # Ask the server not to spend the run encoding live previews.
            "extra_data": {"preview_method": "none"},
        }
        return self.request_json("POST", "/prompt", body, timeout=timeout)

    def interrupt(self) -> None:
        try:
            self.request_json("POST", "/interrupt", {}, timeout=5)
        except ComfyBenchError:
            return

    def open_websocket(self, client_id: str, *, timeout: float) -> WebSocketClient:
        client = WebSocketClient(
            self.target.ws_url(client_id),
            timeout=timeout,
            secure=self.target.secure,
            server_hostname=self.target.hostname,
        )
        client.connect()
        return client

    def get_json(self, path: str, *, timeout: float | None = None) -> dict:
        return self.request_json("GET", path, None, timeout=timeout)

    def request_json(
        self,
        method: str,
        path: str,
        body: dict | None,
        *,
        timeout: float | None = None,
    ) -> dict:
        url = self.target.http_url(path)
        data = None
        headers = {
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
            "Host": self.target.host_header,
            "Origin": self.target.origin,
        }
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener.open(request, timeout=timeout or self.timeout) as response:
                raw = response.read()
                status = getattr(response, "status", 200)
        except ComfyBenchError:
            raise
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            status = exc.code
            return self._reject_http(path, status, raw)
        except urllib.error.URLError as exc:
            raise ComfyBenchError(
                "could not connect to the ComfyUI server. Check --url and that ComfyUI is running."
            ) from exc
        except TimeoutError as exc:
            raise ComfyBenchError("the ComfyUI server did not respond in time") from exc
        except OSError as exc:
            raise ComfyBenchError("could not connect to the ComfyUI server") from exc
        if status >= 400:
            return self._reject_http(path, status, raw)
        if not raw:
            return {}
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ComfyBenchError("the server returned a response that was not JSON") from exc
        if not isinstance(payload, dict):
            raise ComfyBenchError("the server returned JSON that was not an object")
        return payload

    def _reject_http(self, path: str, status: int, raw: bytes) -> dict:
        if path == "/interrupt":
            return {}
        detail = ""
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            payload = None
        if isinstance(payload, dict):
            detail = _prompt_error_detail(payload)
        message = f"the server returned HTTP {status}"
        if detail:
            message = f"{message}: {detail}"
        raise ComfyBenchError(safe_error_message(message))


def _prompt_error_detail(payload: dict) -> str:
    parts: list[str] = []
    error = payload.get("error")
    if isinstance(error, dict):
        kind = error.get("type")
        if isinstance(kind, str) and kind.isidentifier():
            parts.append(kind)
        text = error.get("message")
        if isinstance(text, str) and text.strip():
            parts.append(safe_error_message(text, limit=180))
    elif isinstance(error, str) and error.strip():
        parts.append(safe_error_message(error, limit=180))
    node_errors = payload.get("node_errors")
    if isinstance(node_errors, dict):
        classes: list[str] = []
        for info in node_errors.values():
            if isinstance(info, dict):
                class_type = info.get("class_type")
                if isinstance(class_type, str) and class_type.isidentifier():
                    classes.append(class_type)
        if classes:
            parts.append("nodes " + ", ".join(sorted(set(classes))))
    return "; ".join(parts)


def node_is_present(payload: dict, node_class: str) -> bool:
    """True when /object_info/{class} describes that class.

    Current ComfyUI returns an object keyed by the class name, and an empty
    object when the class is not installed. A body that itself has an input
    spec is also accepted.
    """
    if not isinstance(payload, dict) or not payload:
        return False
    info = payload.get(node_class)
    if isinstance(info, dict) and info:
        return True
    if "input" in payload and node_class not in payload:
        return True
    return False


def queue_depth(payload: dict) -> int:
    running = payload.get("queue_running") or []
    pending = payload.get("queue_pending") or []
    depth = 0
    if isinstance(running, list):
        depth += len(running)
    if isinstance(pending, list):
        depth += len(pending)
    return depth


def history_entry(payload: dict, prompt_id: str) -> dict | None:
    if not isinstance(payload, dict) or not payload:
        return None
    entry = payload.get(prompt_id)
    if isinstance(entry, dict):
        return entry
    if "status" in payload or "outputs" in payload:
        return payload
    return None


def iter_history_messages(entry: dict):
    status = entry.get("status") if isinstance(entry.get("status"), dict) else {}
    messages = status.get("messages") or []
    if not isinstance(messages, list):
        return
    for item in messages:
        if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], dict):
            yield str(item[0]), item[1]
        elif isinstance(item, dict) and isinstance(item.get("type"), str):
            data = item.get("data")
            yield item["type"], data if isinstance(data, dict) else {}


def history_finished(entry: dict) -> tuple[bool, bool]:
    """Return (done, success) from a history entry."""
    status = entry.get("status") if isinstance(entry.get("status"), dict) else {}
    status_str = str(status.get("status_str") or "").lower()
    completed = status.get("completed")
    if completed is True or status_str == "success":
        return True, True
    if status_str in {"error", "failed"} or completed is False:
        return True, False
    return False, False
