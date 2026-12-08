"""Sample device memory while a run is in progress.

/system_stats is always polled. nvidia-smi and rocm-smi are used when those
executables are on PATH. A missing tool, or a tool that fails, is recorded
as unavailable. Samples are a maximum over the poll interval, not a trace
of every allocation.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass

_MIB = 1024 * 1024


@dataclass
class ToolPresence:
    nvidia_smi: bool
    rocm_smi: bool

    @classmethod
    def detect(cls) -> "ToolPresence":
        return cls(
            nvidia_smi=shutil.which("nvidia-smi") is not None,
            rocm_smi=shutil.which("rocm-smi") is not None,
        )


@dataclass
class Sample:
    system_used: int | None = None
    system_total: int | None = None
    torch_used: int | None = None
    nvidia_used: int | None = None
    rocm_used: int | None = None


def memory_from_system_stats(stats: dict) -> tuple[int | None, int | None, int | None]:
    """Used bytes, total bytes, and torch used bytes for the first device.

    A sample where free memory is greater than total memory is ignored.
    """
    devices = stats.get("devices")
    if not isinstance(devices, list) or not devices or not isinstance(devices[0], dict):
        return None, None, None
    device = devices[0]
    total = _number(device.get("vram_total"))
    free = _number(device.get("vram_free"))
    torch_total = _number(device.get("torch_vram_total"))
    torch_free = _number(device.get("torch_vram_free"))
    used = _used(total, free)
    torch_used = _used(torch_total, torch_free)
    total_bytes = int(round(total)) if total is not None else None
    return used, total_bytes, torch_used


def parse_nvidia_smi(text: str) -> list[tuple[int, int, int]]:
    """Parse `nvidia-smi --query-gpu=index,memory.used,memory.total`.

    Values are mebibytes. Rows that do not have three numbers are skipped.
    """
    rows: list[tuple[int, int, int]] = []
    for line in text.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            index = int(float(_numeric(parts[0])))
            used = int(float(_numeric(parts[1])))
            total = int(float(_numeric(parts[2])))
        except ValueError:
            continue
        rows.append((index, used, total))
    return rows


def parse_rocm_smi(text: str) -> list[tuple[int, int | None, int | None]]:
    """Parse rocm-smi VRAM text or JSON. Values are bytes."""
    stripped = text.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            return _rocm_json(json.loads(stripped))
        except json.JSONDecodeError:
            pass
    return _rocm_text(stripped)


def nvidia_used_bytes(text: str, device_index: int | None) -> int | None:
    rows = parse_nvidia_smi(text)
    if not rows:
        return None
    chosen = rows[0]
    if device_index is not None:
        for row in rows:
            if row[0] == device_index:
                chosen = row
                break
    return chosen[1] * _MIB


def rocm_used_bytes(text: str, device_index: int | None) -> int | None:
    rows = parse_rocm_smi(text)
    if not rows:
        return None
    chosen = rows[0]
    if device_index is not None:
        for row in rows:
            if row[0] == device_index:
                chosen = row
                break
    return chosen[1]


class VramMonitor:
    """Poll until stop, keeping the maximum used-memory sample of each source."""

    def __init__(self, probe, interval: float) -> None:
        self._probe = probe
        self._interval = interval if interval > 0 else 0.2
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._busy = False
        self.system_peak: int | None = None
        self.system_total: int | None = None
        self.torch_peak: int | None = None
        self.nvidia_peak: int | None = None
        self.rocm_peak: int | None = None
        self.system_samples = 0
        self.nvidia_samples = 0
        self.rocm_samples = 0

    def start(self) -> None:
        self._sample()
        self._thread = threading.Thread(target=self._run, name="comfy-bench-vram", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=self._interval + 3)
        self._sample()

    def report(self) -> dict:
        source, peak = _headline(
            self.nvidia_peak,
            self.nvidia_samples,
            self.rocm_peak,
            self.rocm_samples,
            self.system_peak,
            self.system_samples,
        )
        return {
            "peak_used_bytes": peak,
            "source": source,
            "system_stats_peak_used_bytes": self.system_peak,
            "system_stats_total_bytes": self.system_total,
            "torch_peak_used_bytes": self.torch_peak,
            "nvidia_smi_peak_used_bytes": self.nvidia_peak,
            "rocm_smi_peak_used_bytes": self.rocm_peak,
            "samples": {
                "system_stats": self.system_samples,
                "nvidia_smi": self.nvidia_samples,
                "rocm_smi": self.rocm_samples,
            },
        }

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self._sample()

    def _sample(self) -> None:
        with self._lock:
            if self._busy:
                return
            self._busy = True
        try:
            sample = self._probe()
        except Exception:
            sample = Sample()
        finally:
            with self._lock:
                self._busy = False
        if not isinstance(sample, Sample):
            return
        if sample.system_used is not None:
            self.system_samples += 1
            self.system_peak = _max(self.system_peak, sample.system_used)
        if sample.system_total is not None:
            self.system_total = sample.system_total
        if sample.torch_used is not None:
            self.torch_peak = _max(self.torch_peak, sample.torch_used)
        if sample.nvidia_used is not None:
            self.nvidia_samples += 1
            self.nvidia_peak = _max(self.nvidia_peak, sample.nvidia_used)
        if sample.rocm_used is not None:
            self.rocm_samples += 1
            self.rocm_peak = _max(self.rocm_peak, sample.rocm_used)


def run_command(argv: list[str], timeout: float) -> str | None:
    """Run a local tool. None if it is missing, slow, or exits non-zero.

    stderr is discarded. It often contains local paths and is not a result.
    """
    kwargs: dict = {
        "capture_output": True,
        "timeout": timeout,
        "check": False,
        "text": True,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        completed = subprocess.run(argv, **kwargs)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout or ""


def query_nvidia_smi(device_index: int | None, timeout: float = 2.0) -> int | None:
    text = run_command(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        timeout,
    )
    if text is None:
        return None
    return nvidia_used_bytes(text, device_index)


def query_rocm_smi(device_index: int | None, timeout: float = 2.0) -> int | None:
    text = run_command(["rocm-smi", "--showmeminfo", "vram", "--json"], timeout)
    if text is None:
        text = run_command(["rocm-smi", "--showmeminfo", "vram"], timeout)
    if text is None:
        return None
    return rocm_used_bytes(text, device_index)


def _headline(nvidia_peak, nvidia_n, rocm_peak, rocm_n, system_peak, system_n):
    if nvidia_n and nvidia_peak is not None:
        return "nvidia-smi", nvidia_peak
    if rocm_n and rocm_peak is not None:
        return "rocm-smi", rocm_peak
    if system_n and system_peak is not None:
        return "system_stats", system_peak
    return "unavailable", None


def _max(current: int | None, value: int) -> int:
    if current is None or value > current:
        return value
    return current


def _used(total: float | None, free: float | None) -> int | None:
    if total is None or free is None or free > total:
        return None
    return int(round(total - free))


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _numeric(text: str) -> str:
    match = re.search(r"\d+(?:\.\d+)?", text)
    if not match:
        raise ValueError("no number")
    return match.group(0)


def _rocm_text(text: str) -> list[tuple[int, int | None, int | None]]:
    found: dict[int, dict[str, int]] = {}
    used_re = re.compile(r"GPU\[(\d+)\].*VRAM Total Used Memory \(B\):\s*(\d+)", re.IGNORECASE)
    total_re = re.compile(r"GPU\[(\d+)\].*VRAM Total Memory \(B\):\s*(\d+)", re.IGNORECASE)
    for match in used_re.finditer(text):
        found.setdefault(int(match.group(1)), {})["used"] = int(match.group(2))
    for match in total_re.finditer(text):
        if "used" in match.group(0).lower():
            continue
        found.setdefault(int(match.group(1)), {})["total"] = int(match.group(2))
    return _rows(found)


def _rocm_json(data) -> list[tuple[int, int | None, int | None]]:
    found: dict[int, dict[str, int]] = {}

    def walk(obj, index: int | None) -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                child = index
                match = re.search(r"(?:card|gpu)\[?(\d+)\]?", str(key), re.IGNORECASE)
                if match:
                    child = int(match.group(1))
                if isinstance(value, (dict, list)):
                    walk(value, child)
                    continue
                number = _byte_value(value)
                if number is None:
                    continue
                label = str(key).lower()
                slot = child if child is not None else 0
                if "vram" in label and "used" in label:
                    found.setdefault(slot, {})["used"] = number
                elif "vram" in label and "total" in label and "used" not in label:
                    found.setdefault(slot, {})["total"] = number
        elif isinstance(obj, list):
            for item_index, item in enumerate(obj):
                walk(item, index if index is not None else item_index)

    walk(data, None)
    return _rows(found)


def _rows(found: dict[int, dict[str, int]]) -> list[tuple[int, int | None, int | None]]:
    return [
        (index, values.get("used"), values.get("total"))
        for index, values in sorted(found.items())
    ]


def _byte_value(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        match = re.search(r"\d+", value)
        if match:
            return int(match.group(0))
    return None
