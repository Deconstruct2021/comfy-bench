import json
import socket

import pytest

from comfy_bench.client import ComfyClient, parse_server_url
from comfy_bench.errors import ComfyBenchError
from comfy_bench.ws import OP_TEXT, SocketReader, build_frame, read_frame


def test_frame_roundtrip_masked_and_plain():
    left, right = socket.socketpair()
    try:
        payload = b'{"type":"progress","data":{"value":1}}'
        left.sendall(build_frame(OP_TEXT, payload, masked=True))
        frame = read_frame(SocketReader(right))
        assert frame.opcode == OP_TEXT
        assert frame.payload == payload
        right.sendall(build_frame(OP_TEXT, b"ab", masked=False, fin=False))
        right.sendall(build_frame(0x0, b"cd", masked=False, fin=True))
        first = read_frame(SocketReader(left))
        # A fresh reader does not share the buffer, so read both from one reader.
    finally:
        left.close()
        right.close()
    assert first.fin is False
    assert first.payload == b"ab"


def test_fragment_reassembly_on_one_reader():
    left, right = socket.socketpair()
    try:
        right.sendall(build_frame(OP_TEXT, b'{"a":', masked=False, fin=False))
        right.sendall(build_frame(0x0, b"1}", masked=False, fin=True))
        reader = SocketReader(left)
        first = read_frame(reader)
        second = read_frame(reader)
    finally:
        left.close()
        right.close()
    assert first.fin is False and second.fin is True
    assert json.loads(first.payload + second.payload) == {"a": 1}


def test_server_url_rejects_secrets_and_other_schemes():
    target = parse_server_url("http://127.0.0.1:8188/")
    assert target.http_url("/system_stats").endswith(":8188/system_stats")
    assert target.ws_url("abc").startswith("ws://127.0.0.1:8188/ws?clientId=abc")
    with pytest.raises(ComfyBenchError):
        parse_server_url("ftp://127.0.0.1/x")
    with pytest.raises(ComfyBenchError):
        parse_server_url("http://user:secret@127.0.0.1:8188")
    with pytest.raises(ComfyBenchError):
        parse_server_url("http://127.0.0.1:8188/comfy?token=1")


def test_redirects_are_not_followed(fake_comfy):
    fake_comfy.state.redirect_stats = True
    client = ComfyClient(fake_comfy.url, timeout=2)
    try:
        with pytest.raises(ComfyBenchError) as caught:
            client.system_stats()
        assert "redirect" in str(caught.value).lower()
        assert "127.0.0.1:9" not in str(caught.value)
    finally:
        client.close()


def test_proxy_env_is_ignored(monkeypatch, fake_comfy):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:9")
    client = ComfyClient(fake_comfy.url, timeout=2)
    try:
        stats = client.system_stats()
    finally:
        client.close()
    assert stats["devices"][0]["name"] == "FakeGPU"


def test_websocket_against_fake_server(fake_comfy):
    client = ComfyClient(fake_comfy.url, timeout=5)
    socket_client = None
    try:
        socket_client = client.open_websocket("client-1", timeout=5)
        seen = None
        for _ in range(20):
            message = socket_client.get(0.2)
            if isinstance(message, dict) and message.get("type") == "status":
                seen = message
                break
        assert seen is not None
        assert socket_client.alive
    finally:
        if socket_client is not None:
            socket_client.close()
        client.close()
