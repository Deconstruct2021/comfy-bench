import json
import subprocess
import sys
from pathlib import Path

from comfy_bench.compare import compare_results
from comfy_bench.errors import ComfyBenchError
from comfy_bench.recording import LIMITS, NEVER_RECORDED, RECORDED
from comfy_bench.runner import run_benchmark
from comfy_bench.vram import ToolPresence
import pytest

from tests.test_runner import _assert_clean, _options


def test_compare_two_results(fake_comfy, tmp_path):
    first = _options(fake_comfy, tmp_path / "a", warmup=0, runs=1)
    run_benchmark(first)
    fake_comfy.state.gpu_name = "OtherFakeGPU"
    second = _options(fake_comfy, tmp_path / "b", warmup=0, runs=1)
    run_benchmark(second)
    out = tmp_path / "cmp"
    payload = compare_results([first.output_dir / "result.json", second.output_dir / "result.json"], out)
    assert [column["label"] for column in payload["columns"]] == ["result", "result-2"]
    assert payload["rows"]
    text = "\n".join((out / name).read_text(encoding="utf-8") for name in ("comparison.json", "comparison.md", "comparison.html"))
    assert "://" not in text
    assert "OtherFakeGPU" in text or "FakeGPU" in text
    html = (out / "comparison.html").read_text(encoding="utf-8")
    assert "<table>" in html
    assert "http://" not in html


def test_compare_refuses_a_result_that_contains_an_address(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "measured",
                "cases": [],
                "note": "http://10.1.2.3/secret",
            }
        ),
        encoding="utf-8",
    )
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"schema_version": 1, "kind": "measured", "cases": []}), encoding="utf-8")
    with pytest.raises(ComfyBenchError) as caught:
        compare_results([bad, other], tmp_path / "out")
    assert "10.1.2.3" not in str(caught.value)
    assert not (tmp_path / "out" / "comparison.json").exists()


def test_cli_help_and_module_entrypoint():
    from comfy_bench.cli import main

    with pytest.raises(SystemExit) as caught:
        main(["--help"])
    assert caught.value.code == 0
    top = subprocess.run(
        [sys.executable, "-m", "comfy_bench", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert top.returncode == 0
    assert "compare" in top.stdout
    completed = subprocess.run(
        [sys.executable, "-m", "comfy_bench", "run", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0
    assert "compare" not in completed.stdout
    assert "--hash-models" in completed.stdout
    assert "--redact-gpu" in completed.stdout


def test_cli_run_against_fake_server(fake_comfy, tmp_path, capsys):
    options = _options(fake_comfy, tmp_path, warmup=0, runs=1)
    from comfy_bench.cli import main

    code = main(
        [
            "run",
            "--url",
            fake_comfy.url,
            "--suite",
            options.suite,
            "--config",
            str(options.config_path),
            "--output-dir",
            str(options.output_dir),
            "--warmup",
            "0",
            "--runs",
            "1",
            "--timeout",
            "10",
            "--poll-interval",
            "0.05",
        ]
    )
    assert code == 0
    assert (options.output_dir / "result.json").is_file()
    assert (options.output_dir / "result.md").is_file()
    assert (options.output_dir / "result.html").is_file()
    captured = capsys.readouterr()
    assert "internal error" not in captured.err


def test_source_does_not_phone_home_or_read_identity():
    root = Path("src/comfy_bench")
    text = "\n".join(path.read_text(encoding="utf-8") for path in root.rglob("*.py"))
    for banned in (
        "import requests",
        "import httpx",
        "import aiohttp",
        "import websockets",
        "socket.gethostname",
        "getpass",
        "platform.node",
        "platform.uname",
        "getlogin",
        "HOSTNAME",
        "COMPUTERNAME",
    ):
        assert banned not in text


def test_readme_matches_the_recording_contract():
    readme = Path("README.md").read_text(encoding="utf-8")
    for line in RECORDED + NEVER_RECORDED + LIMITS:
        assert line in readme
    license_text = Path("LICENSE").read_text(encoding="utf-8")
    assert "Copyright (c) 2026 Deconstruct" in license_text
    assert "Permission is hereby granted" in license_text
    contributing = Path("CONTRIBUTING.md").read_text(encoding="utf-8")
    assert "suite" in contributing.lower()
    assert "result" in contributing.lower()
    workflow = Path(".github/workflows/tests.yml").read_text(encoding="utf-8")
    assert "contents: read" in workflow
    for name in ("ubuntu-latest", "windows-latest", "macos-latest", '"3.10"', '"3.12"'):
        assert name in workflow


def test_environment_drops_path_like_versions(monkeypatch):
    from comfy_bench.environment import collect_environment
    from comfy_bench.vram import ToolPresence

    monkeypatch.setattr("comfy_bench.environment.platform.release", lambda: "/home/privateuser/kernel")
    stats = {
        "system": {
            "os": "linux",
            "python_version": "3.12.0 (/home/privateuser/python)",
            "pytorch_version": "/opt/secret/torch",
            "comfyui_version": "/home/privateuser/ComfyUI",
            "argv": ["/home/privateuser/main.py"],
        },
        "devices": [{"name": "/home/privateuser/gpu", "type": "cuda", "index": 0, "vram_total": 10, "vram_free": 4}],
    }
    env = collect_environment(stats, redact_gpu=False, tools=ToolPresence(False, False))
    blob = json.dumps(env)
    assert "/home/" not in blob
    assert env["comfyui_python"] == "3.12.0"
    assert env["pytorch_version"] is None
    assert env["comfyui_version"] is None
    assert env["gpu_name"] is None
    assert env["runner_os_release"] == "unknown"
    assert "argv" not in env
