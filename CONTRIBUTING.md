# Contributing

comfy-bench is a shared runner. Suites in this repository stay small, use core ComfyUI nodes, and do not carry model files or measured results.

The author name on this project is Deconstruct. Do not add machine names, user names, emails, internal project names, private paths, or real benchmark numbers.

## Add a suite

1. Create a directory `src/comfy_bench/suites/<id>/` with `suite.json` and one API-format workflow JSON file per case.
2. `suite.json` uses `schema_version` 1. Give it an id, a title, a description, defaults (`warmup`, `runs`, `seed`, `timeout_s`, `poll_interval_s`), a `models` object, and a `cases` list.
3. Each case has an id, a title, a short description, and `workflow` set to a file name in the same directory. No directories in that file name.
4. Workflows are the prompt dict ComfyUI's `/prompt` route accepts: node id to `{ "class_type", "inputs" }`. Use links of the form `["node_id", output_index]`.
5. Put `{{seed}}` on every sampler seed. Put `{{model.<slot>}}` on every model file input, and declare that slot under `models`. The slot's `kind` says what the file is (for example `checkpoint`).
6. Bundled suites may use only the core node classes listed as `BUNDLED_CORE_NODES` in `src/comfy_bench/suite.py`. A suite you run locally from a directory is not limited to that list. The runner still asks the server's `/object_info` for every class and stops if one is missing.
7. Do not commit model weights, downloaded files, or a config that points at a real file.
8. Add a test that loads the suite and checks each `class_type` is in `BUNDLED_CORE_NODES`. Follow `tests/test_suite_and_models.py`.

Keep prompts generic and identical across cases when the point of the case is resolution or batch size. Fixed seeds and fixed sampler settings are the point of a shared suite. If you change steps or resolution, it is a different benchmark. Say that in the case description.

A local suite is any directory that contains `suite.json`:

```bash
comfy-bench run --url http://127.0.0.1:8188 --suite ./my-suite --config config.json
```

## Run the tests

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

Tests use the in-process fake server in `tests/fake_comfy.py`. Do not point CI at a real ComfyUI, and do not add a test that needs a GPU or a network.

## Submit results

Results stay on your machine unless you choose to share them.

1. Run the suite with `--cache-none` on the ComfyUI process, as the README describes.
2. Open `result.json` and read the recorded-data list in the file. Confirm it matches what you meant to share.
3. Use `--hash-models` when the comparison depends on the exact file. Use `--redact-gpu` when you do not want the GPU name included.
4. Share `result.json`, `result.md`, and `result.html` together so the limits travel with the numbers.
5. Other people can place those JSON files side by side with `comfy-bench compare`.

Do not commit measured results to this repository. Do not open a pull request whose purpose is a benchmark table. Example files in the repo must come from the fake server and must be marked synthetic, the way `examples/synthetic/` is.

There is no upload endpoint. comfy-bench will not post a result for you.

## Code style

The runtime stays on the Python standard library. The WebSocket client is the small one in `src/comfy_bench/ws.py` because the standard library does not include one. Do not add a dependency for something the standard library already does.

Keep new report fields on the recorded-data list, and keep paths, addresses, host names, and user names out of reports, tests, fixtures, and commit messages.
