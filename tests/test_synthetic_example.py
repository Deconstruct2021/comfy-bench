import json
from pathlib import Path

from comfy_bench.privacy import find_privacy_issues
from comfy_bench.recording import SYNTHETIC_LABEL

ROOT = Path("examples/synthetic")


def test_committed_example_is_labelled_synthetic_and_shareable():
    names = ("result.json", "result.md", "result.html")
    texts = [(ROOT / name).read_text(encoding="utf-8") for name in names]
    blob = "\n".join(texts)
    assert find_privacy_issues(blob) == []
    data = json.loads(texts[0])
    assert data["synthetic"] is True
    assert data["kind"] == "synthetic_example"
    assert data["label"] == SYNTHETIC_LABEL
    assert data["environment"]["gpu_name"] == "FakeGPU"
    assert data["environment"]["runner_os_release"] == "synthetic"
    assert data["environment"]["accelerator"] == "cpu"
    assert [case["id"] for case in data["cases"]] == [
        "txt2img_512",
        "txt2img_1024",
        "txt2img_512_batch4",
        "upscale_vae",
    ]
    assert "red cube" not in blob
    assert SYNTHETIC_LABEL in texts[1]
    assert SYNTHETIC_LABEL in texts[2]
    assert "http://" not in texts[2]
    assert "https://" not in texts[2]
    assert "<script" not in texts[2].lower()
