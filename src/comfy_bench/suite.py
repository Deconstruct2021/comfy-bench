"""Load a benchmark suite of ComfyUI API-format workflows.

Placeholders:
  {{seed}}              integer seed, the same for every timed run
  {{model.<slot>}}      relative model file name from the user config

Bundled suites live next to this package. A path to a directory that
contains suite.json is a local suite.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from comfy_bench.errors import ComfyBenchError

# Core nodes a suite shipped with comfy-bench is allowed to use.
# Local suites are not limited to this set; the running server is checked
# through /object_info instead.
BUNDLED_CORE_NODES = frozenset(
    {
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
    }
)

_PLACEHOLDER = re.compile(r"\{\{([A-Za-z0-9_.]+)\}\}")
_ID = re.compile(r"[a-z][a-z0-9_]{0,63}")


@dataclass
class Case:
    id: str
    title: str
    description: str
    workflow_name: str
    workflow: dict


@dataclass
class Suite:
    id: str
    title: str
    description: str
    directory: Path
    warmup: int
    runs: int
    seed: int
    timeout_s: float
    poll_interval_s: float
    models: dict
    cases: list[Case]

    def case_ids(self) -> list[str]:
        return [case.id for case in self.cases]


def bundled_root() -> Path:
    return Path(__file__).resolve().parent / "suites"


def load_suite(name_or_path: str) -> Suite:
    candidate = Path(name_or_path)
    if candidate.is_dir() and (candidate / "suite.json").is_file():
        return _load_directory(candidate.resolve())
    bundled = bundled_root() / name_or_path
    if bundled.is_dir() and (bundled / "suite.json").is_file():
        return _load_directory(bundled)
    raise ComfyBenchError(
        f"suite {name_or_path!r} was not found. "
        "Pass a bundled suite id such as 'standard', or a directory that contains suite.json."
    )


def required_nodes(suite: Suite) -> dict[str, list[str]]:
    """Map a node class to the case ids that use it."""
    found: dict[str, list[str]] = {}
    for case in suite.cases:
        for node in case.workflow.values():
            if not isinstance(node, dict):
                continue
            class_type = node.get("class_type")
            if not isinstance(class_type, str):
                continue
            found.setdefault(class_type, [])
            if case.id not in found[class_type]:
                found[class_type].append(case.id)
    return found


def apply_workflow(workflow: dict, *, seed: int, model_names: dict[str, str]) -> dict:
    env: dict[str, object] = {"seed": int(seed)}
    for slot, name in model_names.items():
        env[f"model.{slot}"] = name
    replaced = _substitute(workflow, env)
    _reject_leftover_placeholders(replaced)
    return replaced


def extract_settings(workflow: dict) -> dict:
    """Scalar sampler, latent, and scale settings. Prompt text is not copied."""
    samplers = []
    latents = []
    image_scales = []
    latent_scales = []
    vae_decodes = 0
    vae_encodes = 0
    for node_id, node in workflow.items():
        if not isinstance(node, dict):
            continue
        class_type = node.get("class_type")
        inputs = node.get("inputs") if isinstance(node.get("inputs"), dict) else {}
        safe_id = str(node_id) if re.fullmatch(r"[A-Za-z0-9_-]{1,32}", str(node_id)) else None
        if class_type in {"KSampler", "KSamplerAdvanced"}:
            samplers.append(
                {
                    "node": safe_id,
                    "steps": _scalar(inputs.get("steps")),
                    "cfg": _scalar(inputs.get("cfg")),
                    "sampler_name": _token(inputs.get("sampler_name")),
                    "scheduler": _token(inputs.get("scheduler")),
                    "denoise": _scalar(inputs.get("denoise")),
                    "seed": _scalar(inputs.get("seed")),
                }
            )
        elif class_type == "EmptyLatentImage":
            latents.append(
                {
                    "node": safe_id,
                    "width": _scalar(inputs.get("width")),
                    "height": _scalar(inputs.get("height")),
                    "batch_size": _scalar(inputs.get("batch_size")),
                }
            )
        elif class_type in {"ImageScale", "ImageScaleBy"}:
            image_scales.append(
                {
                    "node": safe_id,
                    "width": _scalar(inputs.get("width")),
                    "height": _scalar(inputs.get("height")),
                    "scale_by": _scalar(inputs.get("scale_by")),
                    "upscale_method": _token(inputs.get("upscale_method")),
                }
            )
        elif class_type in {"LatentUpscale", "LatentUpscaleBy"}:
            latent_scales.append(
                {
                    "node": safe_id,
                    "width": _scalar(inputs.get("width")),
                    "height": _scalar(inputs.get("height")),
                    "scale_by": _scalar(inputs.get("scale_by")),
                    "upscale_method": _token(inputs.get("upscale_method")),
                }
            )
        elif class_type in {"VAEDecode", "VAEDecodeTiled"}:
            vae_decodes += 1
        elif class_type in {"VAEEncode", "VAEEncodeTiled"}:
            vae_encodes += 1
    return {
        "samplers": [_drop_none(item) for item in samplers],
        "latents": [_drop_none(item) for item in latents],
        "image_scales": [_drop_none(item) for item in image_scales],
        "latent_scales": [_drop_none(item) for item in latent_scales],
        "vae_decodes": vae_decodes,
        "vae_encodes": vae_encodes,
    }


def _load_directory(directory: Path) -> Suite:
    manifest = _read_json(directory / "suite.json")
    if not isinstance(manifest, dict):
        raise ComfyBenchError("suite.json must be a JSON object")
    if manifest.get("schema_version") != 1:
        raise ComfyBenchError("suite.json schema_version must be 1")
    suite_id = manifest.get("id")
    if not isinstance(suite_id, str) or not _ID.fullmatch(suite_id):
        raise ComfyBenchError("suite id must be a short lowercase name")
    title = _short_text(manifest.get("title"), "suite title")
    description = _short_text(manifest.get("description"), "suite description")
    defaults = manifest.get("defaults") if isinstance(manifest.get("defaults"), dict) else {}
    models = manifest.get("models") if isinstance(manifest.get("models"), dict) else {}
    for slot, spec in models.items():
        if not isinstance(slot, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", slot):
            raise ComfyBenchError("a model slot name is not valid")
        if not isinstance(spec, dict):
            raise ComfyBenchError(f"model slot {slot} must be an object")
    raw_cases = manifest.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ComfyBenchError("suite.json needs at least one case")
    cases: list[Case] = []
    seen: set[str] = set()
    for raw in raw_cases:
        if not isinstance(raw, dict):
            raise ComfyBenchError("a suite case must be an object")
        case_id = raw.get("id")
        if not isinstance(case_id, str) or not _ID.fullmatch(case_id):
            raise ComfyBenchError("a case id must be a short lowercase name")
        if case_id in seen:
            raise ComfyBenchError(f"case id {case_id} is repeated")
        seen.add(case_id)
        workflow_name = raw.get("workflow")
        if not isinstance(workflow_name, str) or "/" in workflow_name or "\\" in workflow_name:
            raise ComfyBenchError(f"case {case_id} needs a workflow file name")
        workflow_path = directory / workflow_name
        if not workflow_path.is_file():
            raise ComfyBenchError(f"case {case_id} is missing its workflow file")
        workflow = _read_json(workflow_path)
        if not isinstance(workflow, dict) or not workflow:
            raise ComfyBenchError(f"case {case_id} workflow must be a non-empty JSON object")
        _validate_workflow(case_id, workflow, models)
        cases.append(
            Case(
                id=case_id,
                title=_short_text(raw.get("title"), f"case {case_id} title"),
                description=_short_text(raw.get("description") or "", f"case {case_id} description")
                if raw.get("description")
                else "",
                workflow_name=workflow_name,
                workflow=workflow,
            )
        )
    return Suite(
        id=suite_id,
        title=title,
        description=description,
        directory=directory,
        warmup=_count(defaults.get("warmup", 1), "warmup", minimum=0),
        runs=_count(defaults.get("runs", 3), "runs", minimum=1),
        seed=_count(defaults.get("seed", 1), "seed", minimum=0),
        timeout_s=_positive(defaults.get("timeout_s", 3600), "timeout_s"),
        poll_interval_s=_positive(defaults.get("poll_interval_s", 0.2), "poll_interval_s"),
        models=models,
        cases=cases,
    )


def _validate_workflow(case_id: str, workflow: dict, models: dict) -> None:
    referenced: set[str] = set()
    saw_seed = False

    def walk(value) -> None:
        nonlocal saw_seed
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, str):
            for match in _PLACEHOLDER.finditer(value):
                key = match.group(1)
                if key == "seed":
                    saw_seed = True
                elif key.startswith("model."):
                    referenced.add(key.split(".", 1)[1])
                else:
                    raise ComfyBenchError(f"case {case_id} has an unknown placeholder {key}")

    walk(workflow)
    if not saw_seed:
        raise ComfyBenchError(f"case {case_id} must include the {{{{seed}}}} placeholder")
    for slot in referenced:
        if slot not in models:
            raise ComfyBenchError(f"case {case_id} uses model slot {slot}, which suite.json does not declare")
    for node_id, node in workflow.items():
        if not isinstance(node, dict) or not isinstance(node.get("class_type"), str):
            raise ComfyBenchError(f"case {case_id} node {node_id} needs a class_type")
        if not isinstance(node.get("inputs"), dict):
            raise ComfyBenchError(f"case {case_id} node {node_id} needs inputs")


def _substitute(value, env: dict):
    if isinstance(value, dict):
        return {key: _substitute(item, env) for key, item in value.items()}
    if isinstance(value, list):
        return [_substitute(item, env) for item in value]
    if isinstance(value, str):
        exact = re.fullmatch(r"\{\{([A-Za-z0-9_.]+)\}\}", value)
        if exact:
            key = exact.group(1)
            if key not in env:
                raise ComfyBenchError(f"workflow placeholder {key} has no value")
            return env[key]

        def replace(match: re.Match) -> str:
            key = match.group(1)
            if key not in env:
                raise ComfyBenchError(f"workflow placeholder {key} has no value")
            return str(env[key])

        return _PLACEHOLDER.sub(replace, value)
    return value


def _reject_leftover_placeholders(value) -> None:
    if isinstance(value, dict):
        for item in value.values():
            _reject_leftover_placeholders(item)
    elif isinstance(value, list):
        for item in value:
            _reject_leftover_placeholders(item)
    elif isinstance(value, str) and "{{" in value:
        raise ComfyBenchError("a workflow placeholder was not replaced")


def _read_json(path: Path):
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ComfyBenchError("could not read a suite file") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ComfyBenchError(f"{path.name} is not valid JSON") from exc


def _short_text(value, label: str) -> str:
    if not isinstance(value, str):
        raise ComfyBenchError(f"{label} must be a string")
    cleaned = " ".join(value.split())
    if not cleaned:
        raise ComfyBenchError(f"{label} is empty")
    if len(cleaned) > 400:
        raise ComfyBenchError(f"{label} is too long")
    return cleaned


def _count(value, label: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ComfyBenchError(f"{label} must be an integer")
    if value < minimum or value > 100000:
        raise ComfyBenchError(f"{label} is out of range")
    return value


def _positive(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ComfyBenchError(f"{label} must be a number")
    if value <= 0 or value > 86400:
        raise ComfyBenchError(f"{label} is out of range")
    return float(value)


def _scalar(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = round(float(value), 6)
    if float(number).is_integer():
        return int(number)
    return number


def _token(value):
    if not isinstance(value, str):
        return None
    if re.fullmatch(r"[A-Za-z0-9 ._+-]{1,40}", value):
        return value
    return None


def _drop_none(item: dict) -> dict:
    return {key: value for key, value in item.items() if value is not None}
