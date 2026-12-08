"""Map suite model slots onto files the user already has.

The name sent to ComfyUI is the relative file name ComfyUI lists, not a
filesystem path. An optional local path is used only to read size and,
when asked, sha256. That path is never returned as a report field.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from comfy_bench.errors import ComfyBenchError

_NAME = re.compile(r"[A-Za-z0-9._+-]+(?:/[A-Za-z0-9._+-]+){0,3}")


@dataclass(frozen=True)
class ResolvedModel:
    slot: str
    kind: str
    comfyui_name: str
    filename: str
    size_bytes: int | None
    sha256: str | None
    sha256_computed: bool
    # Kept off the serialized report. The runner uses it only as a scan fragment.
    local_path: str | None


def load_config(path: Path) -> dict:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ComfyBenchError("could not read the model config file") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ComfyBenchError("the model config file is not valid JSON") from exc
    if not isinstance(data, dict) or not isinstance(data.get("models"), dict):
        raise ComfyBenchError(
            'the model config must be a JSON object with a "models" object'
        )
    return data["models"]


def resolve_models(
    declared: dict,
    configured: dict | None,
    *,
    hash_models: bool,
) -> tuple[list[ResolvedModel], list[str]]:
    """Return report records and path strings that must not appear in the report."""
    if not declared:
        return [], []
    if configured is None:
        slots = ", ".join(sorted(declared))
        raise ComfyBenchError(
            "this suite needs a model config (--config) for: "
            f"{slots}. See the example config. "
            "name is the file ComfyUI already has. "
            "path is an optional local file used only for size and sha256."
        )
    records: list[ResolvedModel] = []
    forbidden: list[str] = []
    for slot, spec in declared.items():
        if slot not in configured:
            raise ComfyBenchError(f"the model config has no slot {slot!r}")
        kind = "model"
        if isinstance(spec, dict) and isinstance(spec.get("kind"), str):
            kind = spec["kind"]
        entry = configured[slot]
        name, local = _entry(slot, entry)
        comfyui_name = validate_model_name(name)
        filename = comfyui_name.split("/")[-1]
        size = None
        digest = None
        local_path = None
        if local is not None:
            file_path = Path(local).expanduser()
            try:
                resolved = file_path.resolve()
            except OSError as exc:
                raise ComfyBenchError(f"could not read the local file for model slot {slot!r}") from exc
            if not resolved.is_file():
                raise ComfyBenchError(f"the local file for model slot {slot!r} was not found")
            try:
                size = resolved.stat().st_size
            except OSError as exc:
                raise ComfyBenchError(f"could not read the local file for model slot {slot!r}") from exc
            filename = resolved.name
            local_path = str(resolved)
            forbidden.append(str(resolved))
            forbidden.append(str(resolved.parent))
            if hash_models:
                digest = sha256_file(resolved)
        elif hash_models:
            raise ComfyBenchError(
                f"model slot {slot!r} needs a local path in the config before it can be hashed"
            )
        records.append(
            ResolvedModel(
                slot=slot,
                kind=kind,
                comfyui_name=comfyui_name,
                filename=filename,
                size_bytes=size,
                sha256=digest,
                sha256_computed=digest is not None,
                local_path=local_path,
            )
        )
    return records, forbidden


def validate_model_name(name: str) -> str:
    if not isinstance(name, str):
        raise ComfyBenchError("a model name must be a string")
    cleaned = name.strip().replace("\\", "/")
    if not cleaned:
        raise ComfyBenchError("a model name is empty")
    if cleaned.startswith("/") or re.match(r"^[A-Za-z]:/", cleaned):
        raise ComfyBenchError(
            "a model name must be the relative file name ComfyUI lists, not a local path. "
            "Put the local path under path in the config."
        )
    if ".." in cleaned.split("/"):
        raise ComfyBenchError("a model name must not contain '..'")
    if "://" in cleaned or cleaned.startswith("{{"):
        raise ComfyBenchError("a model name must be a file name, not a URL or placeholder")
    if not _NAME.fullmatch(cleaned):
        raise ComfyBenchError(
            "a model name may contain letters, numbers, dots, and a few relative folders"
        )
    return cleaned


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _entry(slot: str, entry) -> tuple[str, str | None]:
    if isinstance(entry, str):
        return entry, None
    if not isinstance(entry, dict):
        raise ComfyBenchError(f"model slot {slot!r} must be a name or an object with name")
    name = entry.get("name")
    if not isinstance(name, str):
        raise ComfyBenchError(f"model slot {slot!r} needs a name")
    local = entry.get("path")
    if local is None:
        return name, None
    if not isinstance(local, str) or not local.strip():
        raise ComfyBenchError(f"model slot {slot!r} path must be a string")
    return name, local
