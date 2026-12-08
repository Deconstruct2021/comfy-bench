"""A small WebSocket client.

ComfyUI pushes progress as WebSocket text frames. The Python standard library
has no WebSocket client, and the frames this tool needs (text JSON, ping,
pong, close, and ignored binary previews) are small enough to handle here.
Only the server URL you pass is contacted. Client frames are masked, as the
protocol requires.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import queue
import socket
import ssl
import struct
import threading
import urllib.parse
from dataclasses import dataclass

from comfy_bench.errors import ComfyBenchError

_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_MAX_FRAME = 16 * 1024 * 1024

OP_CONTINUATION = 0x0
OP_TEXT = 0x1
OP_BINARY = 0x2
OP_CLOSE = 0x8
OP_PING = 0x9
OP_PONG = 0xA


@dataclass
class Frame:
    opcode: int
    payload: bytes
    fin: bool = True


class _Reader:
    def read_exact(self, n: int) -> bytes:
        raise NotImplementedError


class SocketReader(_Reader):
    def __init__(self, sock: socket.socket, initial: bytes = b"") -> None:
        self._sock = sock
        self._buf = bytearray(initial)

    def read_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self._sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise ConnectionError("websocket closed")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out


class FileReader(_Reader):
    """Read from a buffered file object, such as an HTTP handler stream."""

    def __init__(self, handle) -> None:
        self._handle = handle

    def read_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self._handle.read(n - len(buf))
            if not chunk:
                raise ConnectionError("websocket closed")
            buf.extend(chunk)
        return bytes(buf)


def accept_key(sec_key: str) -> str:
    digest = hashlib.sha1((sec_key + _GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def build_frame(opcode: int, payload: bytes = b"", *, masked: bool, fin: bool = True) -> bytes:
    if len(payload) > _MAX_FRAME:
        raise ComfyBenchError("websocket frame is too large")
    header = bytearray()
    header.append((0x80 if fin else 0x00) | (opcode & 0x0F))
    length = len(payload)
    mask_bit = 0x80 if masked else 0x00
    if length < 126:
        header.append(mask_bit | length)
    elif length < 65536:
        header.append(mask_bit | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(mask_bit | 127)
        header.extend(struct.pack("!Q", length))
    if masked:
        mask = os.urandom(4)
        header.extend(mask)
        payload = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
    return bytes(header) + payload


def read_frame(reader: _Reader) -> Frame:
    first = reader.read_exact(2)
    fin = bool(first[0] & 0x80)
    opcode = first[0] & 0x0F
    masked = bool(first[1] & 0x80)
    length = first[1] & 0x7F
    if length == 126:
        length = struct.unpack("!H", reader.read_exact(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", reader.read_exact(8))[0]
    if length > _MAX_FRAME:
        raise ComfyBenchError("websocket frame is too large")
    mask = reader.read_exact(4) if masked else b""
    payload = reader.read_exact(length) if length else b""
    if masked:
        payload = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
    return Frame(opcode=opcode, payload=payload, fin=fin)


class WebSocketClient:
    """Background reader of text JSON messages from one ComfyUI socket."""

    def __init__(self, url: str, *, timeout: float, secure: bool, server_hostname: str | None) -> None:
        self._url = url
        self._timeout = timeout
        self._secure = secure
        self._server_hostname = server_hostname
        self._sock: socket.socket | None = None
        self._reader: SocketReader | None = None
        self._messages: queue.Queue[dict | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._closed = threading.Event()
        self.error: BaseException | None = None

    def connect(self) -> None:
        parsed = urllib.parse.urlsplit(self._url)
        if parsed.scheme not in {"ws", "wss"}:
            raise ComfyBenchError("websocket URL scheme is not supported")
        host = parsed.hostname
        if not host:
            raise ComfyBenchError("websocket URL is missing a host")
        port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        raw = socket.create_connection((host, port), timeout=min(self._timeout, 10))
        raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if self._secure:
            context = ssl.create_default_context()
            raw = context.wrap_socket(raw, server_hostname=self._server_hostname or host)
        raw.settimeout(min(self._timeout, 10))
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        path = parsed.path or "/"
        if parsed.query:
            path = path + "?" + parsed.query
        host_header = parsed.netloc
        request = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host_header}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            f"Origin: {'https' if self._secure else 'http'}://{host_header}\r\n"
            "\r\n"
        )
        raw.sendall(request.encode("ascii"))
        reader = SocketReader(raw)
        status, headers, leftover = _read_handshake(reader)
        if "101" not in status:
            raw.close()
            raise ComfyBenchError("the server did not accept the websocket upgrade")
        expected = accept_key(key)
        if headers.get("sec-websocket-accept") != expected:
            raw.close()
            raise ComfyBenchError("the server sent an invalid websocket accept value")
        raw.settimeout(1.0)
        self._sock = raw
        self._reader = SocketReader(raw, leftover)
        self._thread = threading.Thread(target=self._loop, name="comfy-bench-ws", daemon=True)
        self._thread.start()

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def close(self) -> None:
        self._closed.set()
        sock = self._sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2)

    def get(self, timeout: float) -> dict | None:
        """Return the next JSON object, or None on timeout. None also ends the stream."""
        try:
            return self._messages.get(timeout=timeout)
        except queue.Empty:
            return None

    def _loop(self) -> None:
        assert self._reader is not None and self._sock is not None
        fragments: list[bytes] = []
        frag_opcode: int | None = None
        try:
            while not self._closed.is_set():
                try:
                    frame = read_frame(self._reader)
                except socket.timeout:
                    continue
                if frame.opcode in (OP_TEXT, OP_BINARY):
                    if frag_opcode is not None:
                        raise ComfyBenchError("websocket message started during a fragment")
                    if frame.fin:
                        if frame.opcode == OP_TEXT:
                            self._emit_text(frame.payload)
                    else:
                        frag_opcode = frame.opcode
                        fragments = [frame.payload]
                elif frame.opcode == OP_CONTINUATION:
                    if frag_opcode is None:
                        raise ComfyBenchError("websocket continuation without a start")
                    fragments.append(frame.payload)
                    if frame.fin:
                        payload = b"".join(fragments)
                        opcode = frag_opcode
                        fragments = []
                        frag_opcode = None
                        if opcode == OP_TEXT:
                            self._emit_text(payload)
                elif frame.opcode == OP_PING:
                    self._send(OP_PONG, frame.payload)
                elif frame.opcode == OP_CLOSE:
                    break
                elif frame.opcode == OP_PONG:
                    continue
        except Exception as exc:
            if not self._closed.is_set():
                self.error = exc
        finally:
            self._messages.put(None)

    def _emit_text(self, payload: bytes) -> None:
        try:
            message = json.loads(payload.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            return
        if isinstance(message, dict):
            self._messages.put(message)

    def _send(self, opcode: int, payload: bytes) -> None:
        sock = self._sock
        if sock is None:
            return
        try:
            sock.sendall(build_frame(opcode, payload, masked=True))
        except OSError as exc:
            if not self._closed.is_set():
                self.error = exc


def _read_handshake(reader: SocketReader) -> tuple[str, dict[str, str], bytes]:
    data = bytearray()
    while b"\r\n\r\n" not in data:
        data.extend(_read_some(reader))
        if len(data) > 65536:
            raise ComfyBenchError("websocket handshake was too large")
    head, _, rest = bytes(data).partition(b"\r\n\r\n")
    lines = head.decode("iso-8859-1").split("\r\n")
    if not lines or not lines[0]:
        raise ComfyBenchError("websocket handshake was empty")
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            name, value = line.split(":", 1)
            headers[name.strip().lower()] = value.strip()
    return lines[0], headers, rest


def _read_some(reader: SocketReader) -> bytes:
    """Pull whatever the socket has, at least one byte, into the handshake buffer."""
    if reader._buf:
        out = bytes(reader._buf)
        reader._buf.clear()
        return out
    chunk = reader._sock.recv(4096)
    if not chunk:
        raise ConnectionError("websocket closed during handshake")
    return chunk
