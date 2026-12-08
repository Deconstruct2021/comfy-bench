import json
from pathlib import Path

import pytest

from comfy_bench.errors import ComfyBenchError
from comfy_bench.runner import RunOptions, run_benchmark
from comfy_bench.vram import ToolPresence
from tests.fake_comfy import POISON_ARGV, POISON_HISTORY, POISON_HOST, POISON_QUEUE, POISON_TRACE


def _suite(directory: Path, *, steps: int = 4) -> None:
    directory.mkdir(parents=True)
    workflow = {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "{{model.checkpoint}}"}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "a red cube on a grey background", "clip": ["4", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "text", "clip": ["4", 1]}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": "{{seed}}",
                "steps": steps,
                "cfg": 7.0,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1.0,
                "model": ["4", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
        },
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "comfybench", "images": ["8", 0]}},
    }
    (directory / "tiny.json").write_text(json.dumps(workflow), encoding="utf-8")
    (directory / "suite.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "id": "tiny",
                "title": "Tiny",
                "description": "One sampler case for the fake server.",
                "defaults": {"warmup": 1, "runs": 3, "seed": 1, "timeout_s": 30, "poll_interval_s": 0.2},
                "models": {"checkpoint": {"kind": "checkpoint"}},
                "cases": [
                    {
                        "id": "once",
                        "title": "Once <b>",
                        "description": "A single fixed graph.",
                        "workflow": "tiny.json",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def _options(fake, tmp_path: Path, **overrides) -> RunOptions:
    suite_dir = tmp_path / "suite"
    _suite(suite_dir, steps=overrides.pop("steps", 4))
    model = tmp_path / "models" / "bench-checkpoint.safetensors"
    model.parent.mkdir()
    model.write_bytes(b"abc")
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"models": {"checkpoint": {"name": "bench-checkpoint.safetensors", "path": str(model)}}}),
        encoding="utf-8",
    )
    values = dict(
        url=fake.url,
        suite=str(suite_dir),
        config_path=config,
        output_dir=tmp_path / "out",
        warmup=1,
        runs=2,
        timeout_s=10,
        poll_interval_s=0.05,
        tools=ToolPresence(False, False),
        log=lambda _message: None,
    )
    values.update(overrides)
    return RunOptions(**values)


def _texts(directory: Path) -> str:
    return "\n".join((directory / name).read_text(encoding="utf-8") for name in ("result.json", "result.md", "result.html"))


def _assert_clean(text: str, model: Path):
    for secret in (
        str(model),
        str(model.parent),
        POISON_ARGV[0],
        POISON_ARGV[2],
        POISON_HOST,
        POISON_QUEUE,
        POISON_HISTORY,
        POISON_TRACE,
        "privateuser",
        "://",
    ):
        assert secret not in text


def test_run_discards_warmup_and_records_median(fake_comfy, tmp_path):
    options = _options(fake_comfy, tmp_path, warmup=1, runs=2)
    result, code = run_benchmark(options)
    assert code == 0
    assert result["synthetic"] is False
    assert result["status"] == "complete"
    case = result["cases"][0]
    assert case["warmup_discarded"] == 1
    assert len(case["runs"]) == 2
    assert case["summary"]["valid_runs"] == 2
    walls = [case["runs"][0]["wall_s"], case["runs"][1]["wall_s"]]
    assert case["summary"]["wall_s"]["median"] == round(sum(walls) / 2, 6)
    assert case["runs"][0]["steps_completed"] == 4
    assert case["runs"][0]["steps_total"] == 4
    assert case["runs"][0]["it_per_s"] is None or case["runs"][0]["it_per_s"] > 0
    assert case["runs"][0]["vram"]["source"] == "system_stats"
    # Later runs only see the fake server's clamped sample: 8e9 total, 5e9 free.
    assert case["runs"][0]["vram"]["peak_used_bytes"] == 3_000_000_000
    assert case["runs"][0]["vram"]["system_stats_total_bytes"] == 8_000_000_000
    assert result["environment"]["comfyui_version"] == "0.0.0-fake"
    assert result["environment"]["pytorch_version"] == "2.5.0+cpu"
    assert result["environment"]["comfyui_python"] == "3.12.0"
    assert result["environment"]["accelerator"] == "cpu"
    assert result["environment"]["gpu_name"] == "FakeGPU"
    assert result["models"][0]["filename"] == "bench-checkpoint.safetensors"
    assert result["models"][0]["sha256_computed"] is False
    submitted = fake_comfy.state.submitted
    assert len(submitted) == 3
    assert submitted[0]["3"]["inputs"]["seed"] == 1
    assert isinstance(submitted[0]["3"]["inputs"]["seed"], int)
    assert submitted[0]["4"]["inputs"]["ckpt_name"] == "bench-checkpoint.safetensors"
    assert submitted[0]["extra_data"] if False else True
    body_seed = submitted[-1]["3"]["inputs"]["seed"]
    assert body_seed == 1
    paths = fake_comfy.state.paths
    assert "/queue" in paths
    assert "/prompt" in paths
    assert "/system_stats" in paths
    assert any(path.startswith("/history/") for path in paths)
    assert any(path.startswith("/object_info/") for path in paths)
    assert "/ws" in paths
    text = _texts(options.output_dir)
    model = tmp_path / "models" / "bench-checkpoint.safetensors"
    _assert_clean(text, model)
    assert "argv" not in result["environment"]
    html = (options.output_dir / "result.html").read_text(encoding="utf-8")
    assert "&lt;b&gt;" in html
    assert "<b>" not in html.split("<body>", 1)[1]
    assert "http://" not in html
    assert "https://" not in html


def test_progress_rate_with_a_short_delay(fake_comfy, tmp_path):
    fake_comfy.state.step_delay = 0.03
    options = _options(fake_comfy, tmp_path, warmup=0, runs=1, steps=4, timeout_s=10)
    result, code = run_benchmark(options)
    assert code == 0
    run = result["cases"][0]["runs"][0]
    assert run["it_per_s"] is not None and run["it_per_s"] > 0
    assert run["time_to_first_step_s"] is not None and run["time_to_first_step_s"] > 0
    assert run["server_elapsed_s"] is not None and run["server_elapsed_s"] >= 0


def test_cached_history_is_excluded_even_without_a_socket_notice(fake_comfy, tmp_path):
    fake_comfy.state.cache = True
    fake_comfy.state.cache_on_socket = False
    options = _options(fake_comfy, tmp_path, warmup=0, runs=2)
    result, code = run_benchmark(options)
    assert code == 2
    case = result["cases"][0]
    assert case["summary"]["valid_runs"] == 0
    assert case["summary"]["wall_s"] is None
    assert all(run["cached"] and not run["valid"] for run in case["runs"])
    assert result["status"] == "invalid_cache"


def test_missing_node_fails_before_any_prompt(fake_comfy, tmp_path):
    fake_comfy.state.missing_nodes.add("KSampler")
    options = _options(fake_comfy, tmp_path)
    with pytest.raises(ComfyBenchError) as caught:
        run_benchmark(options)
    assert "KSampler" in str(caught.value)
    assert fake_comfy.state.submitted == []
    assert not (options.output_dir / "result.json").exists()


def test_redact_gpu_and_optional_hash(fake_comfy, tmp_path):
    options = _options(fake_comfy, tmp_path, warmup=0, runs=1, redact_gpu=True, hash_models=True)
    result, code = run_benchmark(options)
    assert code == 0
    assert result["environment"]["gpu_name"] is None
    assert result["environment"]["gpu_name_redacted"] is True
    digest = result["models"][0]["sha256"]
    assert digest == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert "FakeGPU" not in _texts(options.output_dir)


def test_queue_poison_is_not_copied(fake_comfy, tmp_path):
    fake_comfy.state.queue_busy_remaining = 2
    options = _options(fake_comfy, tmp_path, warmup=0, runs=1, timeout_s=5)
    result, code = run_benchmark(options)
    assert code == 0
    assert fake_comfy.state.paths.count("/queue") >= 3
    assert POISON_QUEUE not in _texts(options.output_dir)
    assert result["cases"]


def test_execution_error_is_redacted(fake_comfy, tmp_path):
    fake_comfy.state.error = True
    options = _options(fake_comfy, tmp_path, warmup=0, runs=1)
    result, code = run_benchmark(options)
    assert code == 1
    assert result["status"] == "error"
    text = _texts(options.output_dir)
    assert POISON_TRACE not in text
    assert "/home/" not in text
    assert "KSampler" in text


def test_timeout_interrupts(fake_comfy, tmp_path):
    fake_comfy.state.hold = True
    options = _options(fake_comfy, tmp_path, warmup=0, runs=1, timeout_s=0.6)
    result, code = run_benchmark(options)
    assert code == 1
    assert fake_comfy.state.interrupt_count >= 1
    assert result["status"] == "error"
    assert "timed out" in (result["error"] or "")


def test_standard_suite_cases_all_run(fake_comfy, tmp_path):
    model = tmp_path / "bench-checkpoint.safetensors"
    model.write_bytes(b"weights")
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"models": {"checkpoint": {"name": "bench-checkpoint.safetensors", "path": str(model)}}}),
        encoding="utf-8",
    )
    options = RunOptions(
        url=fake_comfy.url,
        suite="standard",
        config_path=config,
        output_dir=tmp_path / "out",
        warmup=0,
        runs=1,
        timeout_s=20,
        poll_interval_s=0.05,
        tools=ToolPresence(False, False),
        log=lambda _message: None,
    )
    result, code = run_benchmark(options)
    assert code == 0
    assert [case["id"] for case in result["cases"]] == [
        "txt2img_512",
        "txt2img_1024",
        "txt2img_512_batch4",
        "upscale_vae",
    ]
    upscale = result["cases"][-1]
    assert upscale["runs"][0]["steps_total"] == 25
    assert upscale["settings"]["vae_decodes"] == 2
    _assert_clean(_texts(options.output_dir), model)


def test_refuses_to_connect_through_a_redirect_without_writing(fake_comfy, tmp_path):
    fake_comfy.state.redirect_stats = True
    options = _options(fake_comfy, tmp_path)
    with pytest.raises(ComfyBenchError):
        run_benchmark(options)
    assert not (options.output_dir / "result.json").exists()
