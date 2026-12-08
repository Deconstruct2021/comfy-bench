"""The contract for what a result file contains.

These strings are copied into every report and repeated in the README.
A test checks that the README still contains each one. Keep them free of
paths, addresses, and URL schemes: they are embedded in the report, and the
report is scanned for those shapes.
"""

from __future__ import annotations

RECORDED: tuple[str, ...] = (
    "comfy-bench version and result schema version",
    "UTC timestamp of the report",
    "suite id, title, seed, warm-up count, and timed run count",
    "case id, title, and numeric sampler, latent, and scale settings",
    "per timed run: wall seconds, sampler iterations per second, time to first step, step counts, cache flag, validity, sampled VRAM peak and its source, sample counts, and server-reported elapsed seconds when present",
    "median, interquartile spread, minimum, maximum, and the 25th and 75th percentiles of those metrics",
    "ComfyUI version, PyTorch version, and accelerator (cuda, rocm, mps, cpu, or unknown)",
    "GPU name reported by the server, unless GPU redaction is on or the name is not a plain device string",
    "device type and device index",
    "server OS family and server Python version number",
    "runner OS family, OS release, CPU architecture, and Python version",
    "whether nvidia-smi and rocm-smi were found on PATH",
    "model slot, kind, the file name the server was asked to load, the local file name with no directory, size in bytes, and sha256 when hashing was requested",
)

NEVER_RECORDED: tuple[str, ...] = (
    "hostname or other machine name",
    "username or home directory",
    "local filesystem paths",
    "IP addresses and the server URL",
    "the server command line and its flags",
    "prompt text",
    "output images, output file names, and queue or history payloads",
    "the raw system stats response",
)

LIMITS: tuple[str, ...] = (
    "Wall time is the client clock from just before the prompt is submitted until completion is observed. It includes that request and the wait for completion. It is not a pure device-kernel time.",
    "Sampler iterations per second use progress events on sampler nodes only. The rate divides completed steps after the first by the busy time between the first and last event on each sampler, so the gap before the first step, and gaps between samplers, are not counted as sampler time. If fewer than two progress events arrive for a sampler, that rate is unavailable.",
    "Time to first step is the arrival of the first sampler progress event that reports a completed step. It includes model setup and that first step.",
    "The VRAM peak is the maximum of samples taken during the run at the poll interval (default 0.2 seconds). A spike between samples is missed. A tool that is missing or fails is unavailable, not zero.",
    "The driver tool and the server count memory differently. Both are sampled when available, and the peaks can disagree. The headline peak prefers nvidia-smi, then rocm-smi, then the server sample.",
    "A fixed prompt can be served from the server output cache. Cached timed runs are dropped from the median. Start ComfyUI with --cache-none so repeats do real work. Model weights can stay loaded across runs either way; the flag turns off reuse of node outputs.",
    "Drivers, library builds, server flags, preview settings, and other programs on the device all change the numbers. Server flags are not recorded, because the command line can contain local paths.",
    "A single discarded warm-up may leave some one-time setup unfinished. Increase the warm-up count if the first timed run is still an outlier.",
    "Only the first device listed by the server is sampled.",
    "Without model hashing, two files with the same name and size can still differ. Pass --hash-models when you need a sha256.",
    "The submit request asks the server to skip live previews. A server that ignores the field may still encode previews, and that time stays inside the wall clock.",
    "VRAM polling sends extra local requests during the run. That overhead is small next to a model step, and it is part of the conditions of the measurement.",
)

SCHEMA_VERSION = 1
SYNTHETIC_LABEL = "SYNTHETIC EXAMPLE DATA FROM THE FAKE SERVER. Not a measurement."
MEASURED_LABEL = "Measured on a local ComfyUI server by comfy-bench."
