"""Copy a small, explicit set of fields out of /system_stats.

Unknown fields are dropped. In particular the command line is never copied:
it usually contains local paths. Version strings that do not look like
versions are dropped rather than stored raw.
"""

from __future__ import annotations

import platform
import re

from comfy_bench.vram import ToolPresence

_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,63}")
_GPU_NAME = re.compile(r"[A-Za-z0-9 ._+():-]{1,80}")
_RELEASE = re.compile(r"[A-Za-z0-9._-]{1,64}")
_ARCH = re.compile(r"[A-Za-z0-9_]{1,32}")
_PY = re.compile(r"(\d+\.\d+\.\d+)")
_TORCH = re.compile(r"(\d+\.\d+\.\d+(?:\+[A-Za-z0-9.]+)?)")
_DEVICE_TYPES = {"cuda", "rocm", "hip", "mps", "metal", "cpu", "xpu"}


def collect_environment(stats: dict, *, redact_gpu: bool, tools: ToolPresence) -> dict:
    system = stats.get("system") if isinstance(stats.get("system"), dict) else {}
    devices = stats.get("devices") if isinstance(stats.get("devices"), list) else []
    primary = _primary_device(devices)
    pytorch = _torch_version(system.get("pytorch_version"))
    device_type = _device_type(primary)
    return {
        "comfyui_version": _version_token(system.get("comfyui_version")),
        "pytorch_version": pytorch,
        "accelerator": _accelerator(device_type, pytorch, tools),
        "gpu_name": _gpu_name(primary, redact_gpu),
        "gpu_name_redacted": bool(redact_gpu),
        "device_type": device_type or "unknown",
        "device_index": _device_index(primary),
        "comfyui_os": _os_family(system.get("os")),
        "comfyui_python": _python_version(system.get("python_version")),
        "runner_os": _runner_os(),
        "runner_os_release": _runner_release(),
        "runner_arch": _runner_arch(),
        "runner_python": platform.python_version(),
        "vram_tools": {
            "nvidia_smi": tools.nvidia_smi,
            "rocm_smi": tools.rocm_smi,
        },
    }


def _primary_device(devices: list) -> dict | None:
    chosen = None
    for device in devices:
        if not isinstance(device, dict):
            continue
        if chosen is None:
            chosen = device
        if str(device.get("type", "")).lower() not in {"", "cpu"}:
            return device
    return chosen


def _device_type(device: dict | None) -> str | None:
    if not device:
        return None
    raw = str(device.get("type") or "").strip().lower()
    if raw in _DEVICE_TYPES:
        return raw
    return None


def _device_index(device: dict | None) -> int | None:
    if not device:
        return None
    value = device.get("index")
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < 0 or value > 64:
        return None
    return value


def _accelerator(device_type: str | None, pytorch: str | None, tools: ToolPresence) -> str:
    if device_type in {"mps", "metal"}:
        return "mps"
    if device_type in {"hip", "rocm"}:
        return "rocm"
    if device_type == "cpu":
        return "cpu"
    if device_type == "cuda":
        if pytorch and "rocm" in pytorch:
            return "rocm"
        if tools.rocm_smi and not tools.nvidia_smi:
            return "rocm"
        return "cuda"
    return "unknown"


def _gpu_name(device: dict | None, redact_gpu: bool) -> str | None:
    if redact_gpu or not device:
        return None
    name = device.get("name")
    if not isinstance(name, str):
        return None
    stripped = name.strip()
    if not _GPU_NAME.fullmatch(stripped):
        return None
    return stripped


def _os_family(value) -> str:
    if not isinstance(value, str):
        return "unknown"
    text = value.strip().lower()
    if text.startswith("linux"):
        return "Linux"
    if text.startswith("win"):
        return "Windows"
    if text.startswith("darwin") or text == "macos":
        return "macOS"
    return "unknown"


def _python_version(value) -> str | None:
    if not isinstance(value, str):
        return None
    match = _PY.search(value)
    return match.group(1) if match else None


def _torch_version(value) -> str | None:
    if not isinstance(value, str):
        return None
    match = _TORCH.search(value.strip())
    if not match:
        return None
    token = match.group(1)
    if "/" in token or "\\" in token:
        return None
    return token


def _version_token(value) -> str | None:
    if not isinstance(value, str):
        return None
    token = value.strip().split()[0]
    if not _TOKEN.fullmatch(token):
        return None
    if "/" in token or "\\" in token:
        return None
    return token


def _runner_os() -> str:
    system = platform.system()
    if system in {"Linux", "Darwin", "Windows"}:
        return system
    return "unknown"


def _runner_release() -> str:
    release = platform.release()
    if _RELEASE.fullmatch(release):
        return release
    return "unknown"


def _runner_arch() -> str:
    machine = platform.machine()
    if _ARCH.fullmatch(machine):
        return machine
    return "unknown"
