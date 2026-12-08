import hashlib
import json
from pathlib import Path

import pytest

from comfy_bench.errors import ComfyBenchError
from comfy_bench.models import resolve_models, sha256_file, validate_model_name
from comfy_bench.suite import BUNDLED_CORE_NODES, apply_workflow, extract_settings, load_suite


def test_standard_suite_uses_only_core_nodes_and_placeholders():
    suite = load_suite("standard")
    assert suite.id == "standard"
    assert [case.id for case in suite.cases] == [
        "txt2img_512",
        "txt2img_1024",
        "txt2img_512_batch4",
        "upscale_vae",
    ]
    widths = []
    batches = []
    for case in suite.cases:
        for node in case.workflow.values():
            assert node["class_type"] in BUNDLED_CORE_NODES
        applied = apply_workflow(case.workflow, seed=7, model_names={"checkpoint": "folder/model.safetensors"})
        assert "{{" not in json.dumps(applied)
        settings = extract_settings(applied)
        assert settings["samplers"]
        assert all(item["seed"] == 7 for item in settings["samplers"])
        assert "red cube" not in json.dumps(settings)
        for latent in settings["latents"]:
            widths.append(latent["width"])
            batches.append(latent["batch_size"])
    assert 512 in widths and 1024 in widths
    assert 4 in batches
    upscale = next(case for case in suite.cases if case.id == "upscale_vae")
    settings = extract_settings(apply_workflow(upscale.workflow, seed=1, model_names={"checkpoint": "m.safetensors"}))
    assert settings["vae_decodes"] == 2
    assert settings["vae_encodes"] == 1
    assert settings["image_scales"][0]["width"] == 1024


def test_apply_workflow_makes_seed_an_int():
    suite = load_suite("standard")
    workflow = apply_workflow(suite.cases[0].workflow, seed=3, model_names={"checkpoint": "m.safetensors"})
    assert workflow["3"]["inputs"]["seed"] == 3
    assert isinstance(workflow["3"]["inputs"]["seed"], int)
    assert workflow["4"]["inputs"]["ckpt_name"] == "m.safetensors"


def test_model_name_rejects_local_paths():
    with pytest.raises(ComfyBenchError):
        validate_model_name("/home/privateuser/model.safetensors")
    with pytest.raises(ComfyBenchError):
        validate_model_name("C:/Users/privateuser/model.safetensors")
    with pytest.raises(ComfyBenchError):
        validate_model_name("../model.safetensors")
    assert validate_model_name("folder/model.safetensors") == "folder/model.safetensors"


def test_resolve_hashes_when_asked_and_records_basename_only(tmp_path: Path):
    blob = b"abc"
    model = tmp_path / "bench-checkpoint.safetensors"
    model.write_bytes(blob)
    declared = {"checkpoint": {"kind": "checkpoint"}}
    configured = {"checkpoint": {"name": "folder/bench-checkpoint.safetensors", "path": str(model)}}
    records, forbidden = resolve_models(declared, configured, hash_models=True)
    assert records[0].comfyui_name == "folder/bench-checkpoint.safetensors"
    assert records[0].filename == "bench-checkpoint.safetensors"
    assert records[0].size_bytes == 3
    assert records[0].sha256 == hashlib.sha256(blob).hexdigest()
    assert records[0].sha256 == sha256_file(model)
    assert str(model.resolve()) in forbidden
    plain, _ = resolve_models(declared, configured, hash_models=False)
    assert plain[0].sha256 is None
    assert plain[0].sha256_computed is False
    assert plain[0].size_bytes == 3


def test_missing_config_names_the_slot():
    suite = load_suite("standard")
    with pytest.raises(ComfyBenchError) as caught:
        resolve_models(suite.models, None, hash_models=False)
    assert "checkpoint" in str(caught.value)
