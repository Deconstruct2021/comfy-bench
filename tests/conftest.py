from __future__ import annotations

import pytest

from tests.fake_comfy import FakeComfy


@pytest.fixture
def fake_comfy():
    server = FakeComfy()
    try:
        yield server
    finally:
        server.close()
