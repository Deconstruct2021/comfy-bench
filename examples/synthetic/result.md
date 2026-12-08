> **SYNTHETIC EXAMPLE DATA FROM THE FAKE SERVER. Not a measurement.**

# comfy-bench Standard

SYNTHETIC EXAMPLE DATA FROM THE FAKE SERVER. Not a measurement.

- Status: complete
- comfy-bench: 0.1.0
- Created (UTC): 2026-12-08T07:35:21Z

## Environment

| Field | Value |
| --- | --- |
| comfyui_version | 0.0.0-fake |
| pytorch_version | 2.5.0+cpu |
| accelerator | cpu |
| gpu_name | FakeGPU |
| gpu_name_redacted | False |
| device_type | cpu |
| device_index | 0 |
| comfyui_os | Linux |
| comfyui_python | 3.12.0 |
| runner_os | Linux |
| runner_os_release | synthetic |
| runner_arch | synthetic |
| runner_python | 3.12.0 |
| nvidia_smi_on_path | False |
| rocm_smi_on_path | False |

## Models

| Slot | Kind | Server file name | Local file name | Size (bytes) | sha256 |
| --- | --- | --- | --- | --- | --- |
| checkpoint | checkpoint | bench-checkpoint.safetensors | bench-checkpoint.safetensors | 17 | not computed |

## Suite

standard: warm-up 1 discarded, timed runs 3, seed 1.

## Text to image, 512x512, batch 1 (`txt2img_512`)

20 steps, euler, normal scheduler, cfg 7, denoise 1. The seed comes from the suite.

Valid timed runs: 3. Warm-up discarded: 1. Warm-up cached: False.

| Metric | Median | Spread (IQR) | Min | Max |
| --- | --- | --- | --- | --- |
| Wall time (s) | 0.602054 | 0.000331 | 0.601671 | 0.602333 |
| Sampler it/s | 49.466911 | 0.088695 | 49.459238 | 49.636628 |
| Time to first step (s) | 0.215834 | 0.000174 | 0.215718 | 0.216065 |
| Peak VRAM (bytes) | 3000000000 | 0.0 | 3000000000 | 3000000000 |

| Run | Valid | Cached | Wall (s) | it/s | First step (s) | Peak VRAM | Source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | True | False | 0.602333 | 49.459238 | 0.215718 | 3000000000 | system_stats |
| 2 | True | False | 0.601671 | 49.636628 | 0.216065 | 3000000000 | system_stats |
| 3 | True | False | 0.602054 | 49.466911 | 0.215834 | 3000000000 | system_stats |

## Text to image, 1024x1024, batch 1 (`txt2img_1024`)

Same sampler settings as the 512 case, at 1024x1024.

Valid timed runs: 3. Warm-up discarded: 1. Warm-up cached: False.

| Metric | Median | Spread (IQR) | Min | Max |
| --- | --- | --- | --- | --- |
| Wall time (s) | 0.602102 | 0.000906 | 0.60131 | 0.603121 |
| Sampler it/s | 49.52258 | 0.037163 | 49.491845 | 49.566171 |
| Time to first step (s) | 0.216637 | 0.001177 | 0.215102 | 0.217456 |
| Peak VRAM (bytes) | 3000000000 | 0.0 | 3000000000 | 3000000000 |

| Run | Valid | Cached | Wall (s) | it/s | First step (s) | Peak VRAM | Source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | True | False | 0.60131 | 49.491845 | 0.215102 | 3000000000 | system_stats |
| 2 | True | False | 0.602102 | 49.52258 | 0.216637 | 3000000000 | system_stats |
| 3 | True | False | 0.603121 | 49.566171 | 0.217456 | 3000000000 | system_stats |

## Text to image, 512x512, batch 4 (`txt2img_512_batch4`)

Same sampler settings as the 512 case, with batch size 4.

Valid timed runs: 3. Warm-up discarded: 1. Warm-up cached: False.

| Metric | Median | Spread (IQR) | Min | Max |
| --- | --- | --- | --- | --- |
| Wall time (s) | 0.602914 | 0.000752 | 0.602616 | 0.604119 |
| Sampler it/s | 49.393801 | 0.082348 | 49.358995 | 49.523691 |
| Time to first step (s) | 0.216082 | 0.000488 | 0.21532 | 0.216297 |
| Peak VRAM (bytes) | 3000000000 | 0.0 | 3000000000 | 3000000000 |

| Run | Valid | Cached | Wall (s) | it/s | First step (s) | Peak VRAM | Source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | True | False | 0.604119 | 49.358995 | 0.216297 | 3000000000 | system_stats |
| 2 | True | False | 0.602914 | 49.393801 | 0.21532 | 3000000000 | system_stats |
| 3 | True | False | 0.602616 | 49.523691 | 0.216082 | 3000000000 | system_stats |

## Upscale with a second VAE pass (`upscale_vae`)

15 steps at 512x512, decode, scale the image to 1024x1024, encode, 10 steps at denoise 0.45, decode again.

Valid timed runs: 3. Warm-up discarded: 1. Warm-up cached: False.

| Metric | Median | Spread (IQR) | Min | Max |
| --- | --- | --- | --- | --- |
| Wall time (s) | 0.703639 | 0.00129 | 0.701864 | 0.704444 |
| Sampler it/s | 49.583371 | 0.156294 | 49.356297 | 49.668885 |
| Time to first step (s) | 0.215444 | 0.000758 | 0.215032 | 0.216547 |
| Peak VRAM (bytes) | 3000000000 | 0.0 | 3000000000 | 3000000000 |

| Run | Valid | Cached | Wall (s) | it/s | First step (s) | Peak VRAM | Source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | True | False | 0.703639 | 49.668885 | 0.216547 | 3000000000 | system_stats |
| 2 | True | False | 0.704444 | 49.356297 | 0.215444 | 3000000000 | system_stats |
| 3 | True | False | 0.701864 | 49.583371 | 0.215032 | 3000000000 | system_stats |

## Recorded data

- comfy-bench version and result schema version
- UTC timestamp of the report
- suite id, title, seed, warm-up count, and timed run count
- case id, title, and numeric sampler, latent, and scale settings
- per timed run: wall seconds, sampler iterations per second, time to first step, step counts, cache flag, validity, sampled VRAM peak and its source, sample counts, and server-reported elapsed seconds when present
- median, interquartile spread, minimum, maximum, and the 25th and 75th percentiles of those metrics
- ComfyUI version, PyTorch version, and accelerator (cuda, rocm, mps, cpu, or unknown)
- GPU name reported by the server, unless GPU redaction is on or the name is not a plain device string
- device type and device index
- server OS family and server Python version number
- runner OS family, OS release, CPU architecture, and Python version
- whether nvidia-smi and rocm-smi were found on PATH
- model slot, kind, the file name the server was asked to load, the local file name with no directory, size in bytes, and sha256 when hashing was requested

## Never recorded

- hostname or other machine name
- username or home directory
- local filesystem paths
- IP addresses and the server URL
- the server command line and its flags
- prompt text
- output images, output file names, and queue or history payloads
- the raw system stats response

## Limits

- Wall time is the client clock from just before the prompt is submitted until completion is observed. It includes that request and the wait for completion. It is not a pure device-kernel time.
- Sampler iterations per second use progress events on sampler nodes only. The rate divides completed steps after the first by the busy time between the first and last event on each sampler, so the gap before the first step, and gaps between samplers, are not counted as sampler time. If fewer than two progress events arrive for a sampler, that rate is unavailable.
- Time to first step is the arrival of the first sampler progress event that reports a completed step. It includes model setup and that first step.
- The VRAM peak is the maximum of samples taken during the run at the poll interval (default 0.2 seconds). A spike between samples is missed. A tool that is missing or fails is unavailable, not zero.
- The driver tool and the server count memory differently. Both are sampled when available, and the peaks can disagree. The headline peak prefers nvidia-smi, then rocm-smi, then the server sample.
- A fixed prompt can be served from the server output cache. Cached timed runs are dropped from the median. Start ComfyUI with --cache-none so repeats do real work. Model weights can stay loaded across runs either way; the flag turns off reuse of node outputs.
- Drivers, library builds, server flags, preview settings, and other programs on the device all change the numbers. Server flags are not recorded, because the command line can contain local paths.
- A single discarded warm-up may leave some one-time setup unfinished. Increase the warm-up count if the first timed run is still an outlier.
- Only the first device listed by the server is sampled.
- Without model hashing, two files with the same name and size can still differ. Pass --hash-models when you need a sha256.
- The submit request asks the server to skip live previews. A server that ignores the field may still encode previews, and that time stays inside the wall clock.
- VRAM polling sends extra local requests during the run. That overhead is small next to a model step, and it is part of the conditions of the measurement.

comfy-bench 0.1.0
