# comfy-bench

comfy-bench is a small community benchmark runner for [ComfyUI](https://github.com/comfyanonymous/ComfyUI). It runs a shared suite of workflows against a ComfyUI server you already started, then writes speed and memory numbers you can compare with someone else.

It is not an official ComfyUI project. It does not download models, call paid APIs, or send results anywhere. The only network connection is the local ComfyUI URL you pass, and HTTP proxy environment variables are ignored.

This is v0.1. The numbers are a repeatable measurement of one graph on one machine. They are not a ranking of hardware.

## Install

Python 3.10 or newer. There are no runtime dependencies.

```bash
python -m pip install .
```

From a checkout, with tests:

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

## Run

Start ComfyUI yourself, with its output cache off, so repeated runs do real work:

```bash
python main.py --cache-none
```

Map the checkpoint the suite asks for. `name` is the file name ComfyUI already lists. `path` is optional and is used only on this machine for the file size and, if you ask, a sha256. The path is not sent to ComfyUI and is not written into the report. See `examples/config.example.json`.

```bash
comfy-bench run --url http://127.0.0.1:8188 --suite standard --config config.json
```

Useful flags:

| Flag | Meaning |
| --- | --- |
| `--warmup N` | Runs to execute and discard before timing. The standard suite uses 1. |
| `--runs N` | Timed runs to keep. The standard suite uses 3. |
| `--seed N` | Fixed seed for every run. The standard suite uses 1. |
| `--timeout SECONDS` | Give up on one run after this many seconds (default 3600). |
| `--poll-interval SECONDS` | How often to sample VRAM (default 0.2). |
| `--hash-models` | Read each local model file and record its sha256. Off unless you set this. |
| `--redact-gpu` | Leave the GPU name out of the report. |
| `--case ID` | Run one case. Repeat the flag for several. |
| `--output-dir DIR` | Where to write the report. Default `comfy-bench-out`. |

The command writes three files: `result.json`, `result.md`, and `result.html`. The HTML file is self-contained. Opening it does not load anything else.

Exit code 0 means every timed run was used. Exit code 2 means a timed run was served from ComfyUI's output cache and was left out of the median. Exit code 1 means the run failed.

Compare several result files:

```bash
comfy-bench compare one/result.json two/result.json --output-dir comfy-bench-compare
```

That writes `comparison.json`, `comparison.md`, and `comparison.html`.

## What the standard suite does

The suite is JSON workflows in ComfyUI's API format, using only core nodes. No model file is included.

Every case uses the same prompt, the euler sampler, the normal scheduler, cfg 7, and the suite seed.

| Case | What it measures |
| --- | --- |
| `txt2img_512` | 512x512, batch 1, 20 steps, denoise 1 |
| `txt2img_1024` | 1024x1024, batch 1, same sampler settings |
| `txt2img_512_batch4` | 512x512, batch 4, same sampler settings |
| `upscale_vae` | 15 steps at 512x512, decode, scale the image to 1024x1024, encode, 10 steps at denoise 0.45, decode again |

The 1024 and batch-4 cases do more work than the 512 case. On a CPU they can take a long time. Raise `--timeout` if a run needs longer than an hour.

Workflows live in `src/comfy_bench/suites/standard/`. The prompt text stays in those files. It is not copied into the result.

## How a run is timed

Warm-up runs execute and are thrown away. They are there so weights can load before the clock starts. Their timings are not stored. The report only says how many were discarded, and whether that warm-up itself was cached.

Each timed run:

1. Waits until `/queue` is empty. Someone else's job is not included, and the queue body is not stored.
2. Opens no extra connection beyond the server you named. Progress is read from the WebSocket (`/ws`).
3. Submits the workflow to `/prompt`. The request asks ComfyUI to skip live previews (`preview_method` `none`). The seed and the other settings stay fixed.
4. Samples `/system_stats` on the poll interval. If `nvidia-smi` or `rocm-smi` is on `PATH`, it is sampled too.
5. Stops at `execution_success`, an execution error, or `/history` if the socket drops.

Before the first case, `/object_info` is checked for every node class the workflow uses. If one is missing, comfy-bench stops and names it. It does not install nodes.

The client speaks the documented HTTP and WebSocket API only. It does not import ComfyUI.

### Metrics

Wall time, sampler it/s, time to first step, and the VRAM peak are defined in the limits below. The summary of the valid timed runs is the median and the interquartile spread (75th percentile minus 25th percentile, linear type-7 percentiles). The minimum, maximum, and the two quartiles are stored as well. Cached timed runs stay in the per-run list and are left out of that summary.

The headline VRAM peak uses `nvidia-smi` if it returned samples, otherwise `rocm-smi`, otherwise `/system_stats`, otherwise `unavailable`. `nvidia-smi` reports mebibytes; those are stored as bytes using 1024x1024. A missing tool is `unavailable`, not zero.

Accelerator is `cuda`, `rocm`, `mps`, `cpu`, or `unknown`, from the first non-CPU device `/system_stats` lists. PyTorch on ROCm often reports the device type as `cuda`. comfy-bench labels that `rocm` when the PyTorch version says rocm, or when `rocm-smi` works and `nvidia-smi` does not.

## Recorded data

A result file records only the following:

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

The same list is embedded in every report. Version strings that do not look like versions are dropped instead of being copied raw. The Python version kept from the server is the `X.Y.Z` number only.

## Never recorded

- hostname or other machine name
- username or home directory
- local filesystem paths
- IP addresses and the server URL
- the server command line and its flags
- prompt text
- output images, output file names, and queue or history payloads
- the raw system stats response

`--redact-gpu` also omits the GPU name. The report is scanned before it is written. If a local path or an address shape is present, the file is not written.

The terminal may print the output directory you chose so you can find the files. That line is not part of the report. Do not paste a shell transcript if you meant to share only the report.

## Limits

These limits are part of the result. Read them before comparing two files.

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

Two people should compare results only when the suite, seed, and model digest match. A different ComfyUI build, a different attention implementation, or another program using the device will move the numbers. comfy-bench does not try to hide that.

There is no image-quality score. This tool measures time and memory.

## Example report

`examples/synthetic/` is synthetic example data from the fake server used in tests. It is not a measurement and it is not a hardware preset. The file says so in `label` and `synthetic`.

## Tests

Tests start an in-process fake ComfyUI (HTTP and WebSocket) and do not need a real ComfyUI or a GPU. GitHub Actions runs them on Ubuntu, Windows, and macOS, on Python 3.10 and 3.12.

```bash
python -m pytest
```

## License

MIT. Copyright (c) 2026 Deconstruct.
