"""In-process ComfyUI stand-in: local HTTP plus a WebSocket.

The real server is not imported. Responses include poison strings (a home
path, an address, a made-up host name) so tests can prove those values never
land in a report.
"""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from comfy_bench.metrics import TIMED_NODE_CLASSES
from comfy_bench.ws import (
    OP_CLOSE,
    OP_CONTINUATION,
    OP_PING,
    OP_PONG,
    OP_TEXT,
    SocketReader,
    accept_key,
    build_frame,
    read_frame,
)

KNOWN_NODES = (
    "CheckpointLoaderSimple",
    "CLIPTextEncode",
    "EmptyLatentImage",
    "KSampler",
    "KSamplerAdvanced",
    "VAEDecode",
    "VAEEncode",
    "VAEDecodeTiled",
    "VAEEncodeTiled",
    "SaveImage",
    "PreviewImage",
    "ImageScale",
    "ImageScaleBy",
    "LatentUpscale",
    "LatentUpscaleBy",
)

POISON_ARGV = ["/home/privateuser/secret-project/main.py", "--listen", "10.9.8.7"]
POISON_HOST = "lab-box-should-not-appear"
POISON_QUEUE = "/home/privateuser/queue-secret"
POISON_HISTORY = "HISTORYPOISON_SECRET"
POISON_TRACE = 'File "/home/privateuser/ComfyUI/nodes.py", line 1, in run'


class State:
    def __init__(self) -> None:
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.paths: list[str] = []
        self.pending: list[tuple[str, dict]] = []
        self.submitted: list[dict] = []
        self.history: dict[str, dict] = {}
        self.missing_nodes: set[str] = set()
        self.cache = False
        self.cache_on_socket = True
        self.error = False
        self.hold = False
        self.step_delay = 0.0
        self.interrupt_count = 0
        self.redirect_stats = False
        self.queue_busy_remaining = 0
        self.vram_total = 8_000_000_000
        self.vram_free_values = [7_000_000_000, 6_000_000_000, 4_000_000_000, 5_000_000_000]
        self.vram_index = 0
        self.gpu_name = "FakeGPU"
        self.device_type = "cpu"
        self.pongs: list[bytes] = []

    def note(self, path: str) -> None:
        with self.lock:
            self.paths.append(path)

    def next_free(self) -> int:
        with self.lock:
            index = min(self.vram_index, len(self.vram_free_values) - 1)
            self.vram_index += 1
            return self.vram_free_values[index]

    def enqueue(self, prompt_id: str, workflow: dict) -> None:
        with self.lock:
            self.pending.append((prompt_id, workflow))
            self.submitted.append(workflow)

    def pop_prompt(self) -> tuple[str, dict] | None:
        with self.lock:
            if not self.pending:
                return None
            return self.pending.pop(0)


class FakeComfy:
    def __init__(self, state: State | None = None) -> None:
        self.state = state or State()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self.state))
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, name="fake-comfy", daemon=True)
        self.thread.start()
        host, port = self.httpd.server_address
        self.url = f"http://{host}:{port}"

    def close(self) -> None:
        self.state.stop.set()
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


def _handler(state: State):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # noqa: ARG002
            return

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            state.note(path)
            if path == "/ws":
                self._websocket()
                return
            if path == "/system_stats":
                if state.redirect_stats:
                    self.send_response(302)
                    self.send_header("Location", "http://127.0.0.1:9/nope")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self._json(200, _system_stats(state))
                return
            if path == "/queue":
                self._json(200, _queue(state))
                return
            if path.startswith("/history/"):
                prompt_id = urllib.parse.unquote(path[len("/history/") :])
                entry = state.history.get(prompt_id)
                self._json(200, {prompt_id: entry} if entry else {})
                return
            if path.startswith("/object_info/"):
                name = urllib.parse.unquote(path[len("/object_info/") :])
                if name in state.missing_nodes or name not in KNOWN_NODES:
                    self._json(200, {})
                else:
                    self._json(200, {name: {"input": {"required": {}}}})
                return
            if path == "/object_info":
                payload = {
                    name: {"input": {"required": {}}}
                    for name in KNOWN_NODES
                    if name not in state.missing_nodes
                }
                self._json(200, payload)
                return
            self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            state.note(path)
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length else b""
            if path == "/interrupt":
                with state.lock:
                    state.interrupt_count += 1
                self._json(200, {})
                return
            if path == "/prompt":
                try:
                    body = json.loads(raw.decode("utf-8")) if raw else {}
                except json.JSONDecodeError:
                    self._json(400, {"error": {"type": "invalid", "message": "bad json"}})
                    return
                prompt = body.get("prompt") if isinstance(body, dict) else None
                if not isinstance(prompt, dict):
                    self._json(400, {"error": {"type": "no_prompt", "message": "No prompt provided"}})
                    return
                prompt_id = str(uuid.uuid4())
                state.enqueue(prompt_id, prompt)
                self._json(200, {"prompt_id": prompt_id, "number": 1, "node_errors": {}})
                return
            self._json(404, {"error": "not found"})

        def _json(self, status: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.close_connection = True
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _websocket(self) -> None:
            key = self.headers.get("Sec-WebSocket-Key")
            if not key:
                self._json(400, {"error": "missing key"})
                return
            self.send_response(101, "Switching Protocols")
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", accept_key(key))
            self.end_headers()
            self.close_connection = True
            try:
                self.connection.settimeout(0.2)
                # Read frames from the raw socket. The request buffer is not
                # usable after a timeout, and the client has not sent frames yet.
                _socket_session(self.connection, self.wfile, state)
            except Exception:
                return

    return Handler


def _socket_session(sock: socket.socket, wfile, state: State) -> None:
    reader = SocketReader(sock)
    status = {"type": "status", "data": {"status": {"exec_info": {"queue_remaining": 0}}}}
    raw = json.dumps(status).encode("utf-8")
    mid = max(1, len(raw) // 2)
    _send(wfile, build_frame(OP_TEXT, raw[:mid], masked=False, fin=False))
    _send(wfile, build_frame(OP_CONTINUATION, raw[mid:], masked=False, fin=True))
    _send(wfile, build_frame(OP_PING, b"hi", masked=False))
    while not state.stop.is_set():
        item = state.pop_prompt()
        if item is not None:
            try:
                _emit(wfile, state, item[0], item[1])
            except (BrokenPipeError, ConnectionError, OSError):
                return
            continue
        try:
            frame = read_frame(reader)
        except socket.timeout:
            continue
        except (ConnectionError, OSError):
            return
        if frame.opcode == OP_PONG:
            with state.lock:
                state.pongs.append(frame.payload)
        elif frame.opcode == OP_PING:
            _send(wfile, build_frame(OP_PONG, frame.payload, masked=False))
        elif frame.opcode == OP_CLOSE:
            return


def _emit(wfile, state: State, prompt_id: str, workflow: dict) -> None:
    started = int(time.time() * 1000)
    messages: list = [["execution_start", {"prompt_id": prompt_id, "timestamp": started}]]
    _send_json(wfile, "execution_start", {"prompt_id": prompt_id, "timestamp": started})
    if state.hold:
        while not state.stop.is_set() and state.interrupt_count == 0:
            time.sleep(0.05)
        return
    if state.error:
        data = {
            "prompt_id": prompt_id,
            "node_id": "3",
            "node_type": "KSampler",
            "exception_type": "RuntimeError",
            "exception_message": "failed " + POISON_TRACE,
            "traceback": [POISON_TRACE],
            "current_inputs": {"ckpt": POISON_QUEUE},
        }
        _send_json(wfile, "execution_error", data)
        messages.append(["execution_error", {"prompt_id": prompt_id, "node_type": "KSampler"}])
        _store_history(state, prompt_id, messages, success=False)
        return
    cached = [
        node_id
        for node_id, node in workflow.items()
        if isinstance(node, dict) and node.get("class_type") in TIMED_NODE_CLASSES
    ]
    if state.cache:
        messages.append(["execution_cached", {"nodes": cached, "prompt_id": prompt_id}])
        if state.cache_on_socket:
            _send_json(wfile, "execution_cached", {"nodes": cached, "prompt_id": prompt_id})
    else:
        for node_id, node in workflow.items():
            if not isinstance(node, dict) or node.get("class_type") not in {"KSampler", "KSamplerAdvanced"}:
                continue
            steps = node.get("inputs", {}).get("steps", 4)
            try:
                steps = int(steps)
            except (TypeError, ValueError):
                steps = 4
            _send_json(wfile, "executing", {"node": node_id, "prompt_id": prompt_id})
            for value in range(1, steps + 1):
                if not _sleep(state, state.step_delay):
                    return
                _send_json(
                    wfile,
                    "progress",
                    {"node": node_id, "prompt_id": prompt_id, "value": value, "max": steps},
                )
    finished = int(time.time() * 1000)
    messages.append(["execution_success", {"prompt_id": prompt_id, "timestamp": finished}])
    _store_history(state, prompt_id, messages, success=True)
    _send_json(wfile, "execution_success", {"prompt_id": prompt_id, "timestamp": finished})
    _send_json(wfile, "executing", {"node": None, "prompt_id": prompt_id})


def _store_history(state: State, prompt_id: str, messages: list, *, success: bool) -> None:
    state.history[prompt_id] = {
        "outputs": {
            "9": {
                "images": [
                    {
                        "filename": POISON_HISTORY + ".png",
                        "subfolder": "/home/privateuser/output",
                        "type": "output",
                    }
                ]
            }
        },
        "status": {
            "status_str": "success" if success else "error",
            "completed": success,
            "messages": messages,
        },
    }


def _system_stats(state: State) -> dict:
    free = state.next_free()
    return {
        "system": {
            "os": "linux",
            "python_version": "3.12.0 (main, Jan 1 2026, 00:00:00) [GCC 13.0.0]",
            "pytorch_version": "2.5.0+cpu",
            "comfyui_version": "0.0.0-fake",
            "embedded_python": False,
            "argv": list(POISON_ARGV),
            "hostname": POISON_HOST,
            "ram_total": 1000,
            "ram_free": 500,
        },
        "devices": [
            {
                "name": state.gpu_name,
                "type": state.device_type,
                "index": 0,
                "vram_total": state.vram_total,
                "vram_free": free,
                "torch_vram_total": state.vram_total,
                "torch_vram_free": free,
            }
        ],
    }


def _queue(state: State) -> dict:
    with state.lock:
        busy = state.queue_busy_remaining > 0
        if busy:
            state.queue_busy_remaining -= 1
    if busy:
        return {
            "queue_running": [[0, "other", {"poison": POISON_QUEUE}, {}, []]],
            "queue_pending": [],
        }
    return {"queue_running": [], "queue_pending": []}


def _send_json(wfile, event: str, data: dict) -> None:
    _send(wfile, build_frame(OP_TEXT, json.dumps({"type": event, "data": data}).encode("utf-8"), masked=False))


def _send(wfile, payload: bytes) -> None:
    wfile.write(payload)
    wfile.flush()


def _sleep(state: State, seconds: float) -> bool:
    if seconds <= 0:
        return not state.stop.is_set()
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if state.stop.is_set():
            return False
        time.sleep(min(0.01, deadline - time.monotonic()))
    return True
