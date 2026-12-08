"""Run a suite against one local ComfyUI server and write the three reports."""

from __future__ import annotations

import re
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from comfy_bench import __version__
from comfy_bench.client import (
    ComfyClient,
    history_entry,
    history_finished,
    iter_history_messages,
    node_is_present,
    queue_depth,
)
from comfy_bench.environment import collect_environment
from comfy_bench.errors import EXIT_ERROR, EXIT_INVALID, EXIT_OK, ComfyBenchError
from comfy_bench.metrics import ProgressEvent, heavy_cached_nodes, progress_metrics, sampler_node_ids
from comfy_bench.models import ResolvedModel, load_config, resolve_models
from comfy_bench.privacy import assert_report_text_is_shareable, safe_error_message
from comfy_bench.recording import MEASURED_LABEL, SCHEMA_VERSION, SYNTHETIC_LABEL
from comfy_bench.report import dumps, write_result
from comfy_bench.stats import summarize
from comfy_bench.suite import Suite, apply_workflow, extract_settings, load_suite, required_nodes
from comfy_bench.vram import Sample, ToolPresence, VramMonitor, memory_from_system_stats, query_nvidia_smi, query_rocm_smi


@dataclass
class RunOptions:
    url: str
    suite: str
    config_path: Path | None
    output_dir: Path
    warmup: int | None = None
    runs: int | None = None
    seed: int | None = None
    timeout_s: float | None = None
    hash_models: bool = False
    redact_gpu: bool = False
    poll_interval_s: float | None = None
    cases: list[str] | None = None
    synthetic: bool = False
    tools: ToolPresence | None = None
    log: object | None = None


@dataclass
class _Once:
    wall_s: float
    server_elapsed_s: float | None
    metrics: dict
    cached: bool
    cached_nodes: list[str]
    valid: bool
    invalid_reason: str | None
    error: str | None
    vram: dict


def run_benchmark(options: RunOptions) -> tuple[dict | None, int]:
    """Run the suite. Returns the report object and a process exit code.

    A report is written when at least one prompt was submitted, including
    when a later case fails. Usage errors (bad suite, bad config, no
    connection, missing nodes) raise ComfyBenchError and write nothing.
    """
    suite = load_suite(options.suite)
    selected = _select_cases(suite, options.cases)
    warmup = suite.warmup if options.warmup is None else options.warmup
    timed = suite.runs if options.runs is None else options.runs
    seed = suite.seed if options.seed is None else options.seed
    timeout_s = suite.timeout_s if options.timeout_s is None else options.timeout_s
    interval = suite.poll_interval_s if options.poll_interval_s is None else options.poll_interval_s
    _check_counts(warmup, timed, seed, timeout_s, interval)

    configured = load_config(options.config_path) if options.config_path else None
    if suite.models and options.config_path is None:
        configured = None
    models, forbidden = resolve_models(suite.models, configured, hash_models=options.hash_models)
    names = {model.slot: model.comfyui_name for model in models}
    log = options.log or _stderr
    tools = options.tools if options.tools is not None else ToolPresence.detect()

    client = ComfyClient(options.url, timeout=30)
    socket = None
    try:
        try:
            stats = client.system_stats(timeout=30)
        except ComfyBenchError:
            raise
        forbidden.extend(_fragments_from_stats(stats))
        environment = collect_environment(stats, redact_gpu=options.redact_gpu, tools=tools)
        if options.synthetic:
            # The example report is not a measurement of this machine.
            environment = dict(environment)
            environment["runner_os"] = "Linux"
            environment["runner_os_release"] = "synthetic"
            environment["runner_arch"] = "synthetic"
            environment["runner_python"] = "3.12.0"
            environment["vram_tools"] = {"nvidia_smi": False, "rocm_smi": False}
        _check_nodes(client, suite)
        client_id = str(uuid.uuid4())
        socket = client.open_websocket(client_id, timeout=timeout_s)
        device_index = environment.get("device_index")
        probe = _probe_factory(client, device_index if isinstance(device_index, int) else None, tools)
        result, code = _run_cases(
            client=client,
            socket=socket,
            client_id=client_id,
            suite=suite,
            cases=selected,
            models=models,
            names=names,
            environment=environment,
            warmup=warmup,
            timed=timed,
            seed=seed,
            timeout_s=timeout_s,
            interval=interval,
            synthetic=options.synthetic,
            probe=probe,
            log=log,
        )
    finally:
        if socket is not None:
            socket.close()
        client.close()

    _reject_fragments(dumps(result), forbidden)
    write_result(result, options.output_dir)
    return result, code


def _run_cases(
    *,
    client,
    socket,
    client_id: str,
    suite: Suite,
    cases,
    models: list[ResolvedModel],
    names: dict[str, str],
    environment: dict,
    warmup: int,
    timed: int,
    seed: int,
    timeout_s: float,
    interval: float,
    synthetic: bool,
    probe,
    log,
) -> tuple[dict, int]:
    result = _blank_result(
        suite=suite,
        models=models,
        environment=environment,
        warmup=warmup,
        timed=timed,
        seed=seed,
        synthetic=synthetic,
    )
    code = EXIT_OK
    for index, case in enumerate(cases):
        log(f"case {case.id}")
        workflow = apply_workflow(case.workflow, seed=seed, model_names=names)
        try:
            case_result, failed = _run_case(
                client=client,
                socket=socket,
                client_id=client_id,
                case=case,
                workflow=workflow,
                warmup=warmup,
                timed=timed,
                timeout_s=timeout_s,
                interval=interval,
                probe=probe,
                log=log,
            )
        except ComfyBenchError as exc:
            result["status"] = "error"
            result["error"] = safe_error_message(str(exc))
            result["not_run"] = [item.id for item in cases[index:]]
            code = EXIT_ERROR
            break
        result["cases"].append(case_result)
        if failed == "error":
            result["status"] = "error"
            result["error"] = case_result.get("error") or "a timed run failed"
            result["not_run"] = [item.id for item in cases[index + 1 :]]
            code = EXIT_ERROR
            break
        if failed == "cached":
            code = EXIT_INVALID
    if code == EXIT_INVALID and result["status"] == "complete":
        result["status"] = "invalid_cache"
    if code == EXIT_INVALID:
        result["error"] = (
            "one or more timed runs were served from the ComfyUI output cache and were excluded. "
            "Start ComfyUI with --cache-none and run the suite again."
        )
    return result, code


def _run_case(
    *,
    client,
    socket,
    client_id: str,
    case,
    workflow: dict,
    warmup: int,
    timed: int,
    timeout_s: float,
    interval: float,
    probe,
    log,
) -> tuple[dict, str | None]:
    sampler_ids = sampler_node_ids(workflow)
    settings = extract_settings(workflow)
    runs = []
    warmup_cached = False
    failure: str | None = None
    error_text = None
    for index in range(warmup + timed):
        is_warmup = index < warmup
        label = "warm-up" if is_warmup else f"run {index - warmup + 1}/{timed}"
        log(f"  {case.id} {label}")
        try:
            outcome = _execute_once(
                client=client,
                socket=socket,
                client_id=client_id,
                case_id=case.id,
                workflow=workflow,
                sampler_ids=sampler_ids,
                timeout_s=timeout_s,
                interval=interval,
                probe=probe,
            )
        except ComfyBenchError as exc:
            error_text = safe_error_message(str(exc))
            failure = "error"
            break
        if is_warmup:
            if outcome.cached:
                warmup_cached = True
                log("  warm-up was cached and did not time the sampler or VAE")
            continue
        runs.append(_public_run(len(runs) + 1, outcome))
        if outcome.cached:
            log("  cached run excluded from the median")
            failure = failure or "cached"
        elif not outcome.valid:
            error_text = outcome.error or "the run failed"
            failure = "error"
            break
    notes = []
    if warmup_cached:
        notes.append("The warm-up was cached, so it did not execute the timed nodes.")
    if any(run["cached"] for run in runs):
        notes.append(
            "A timed run was cached and excluded from the median. "
            "Start ComfyUI with --cache-none so repeated prompts do real work."
        )
    summary = _summarize(runs)
    case_result = {
        "id": case.id,
        "title": case.title,
        "description": case.description,
        "nodes_required": sorted(
            {
                node.get("class_type")
                for node in workflow.values()
                if isinstance(node, dict) and isinstance(node.get("class_type"), str)
            }
        ),
        "settings": settings,
        "warmup_discarded": warmup,
        "warmup_cached": warmup_cached,
        "runs": runs,
        "summary": summary,
        "notes": notes,
        "error": error_text,
    }
    return case_result, failure


def _execute_once(
    *,
    client: ComfyClient,
    socket,
    client_id: str,
    case_id: str,
    workflow: dict,
    sampler_ids: set[str],
    timeout_s: float,
    interval: float,
    probe,
) -> _Once:
    _wait_until_idle(client, timeout_s, case_id)
    monitor = VramMonitor(probe, interval)
    events: list[ProgressEvent] = []
    cached: set[str] = set()
    error_text = None
    saw_success = False
    monitor.start()
    t0 = time.perf_counter()
    try:
        response = client.submit(workflow, client_id, timeout=min(timeout_s, 60))
        prompt_id = response.get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id:
            raise ComfyBenchError(f"case {case_id} was not accepted by the server")
        node_errors = response.get("node_errors")
        if isinstance(node_errors, dict) and node_errors:
            raise ComfyBenchError(f"case {case_id} was rejected by the server")
        deadline = time.monotonic() + timeout_s
        done = False
        next_history = 0.0
        while time.monotonic() < deadline and not done:
            if socket is not None and socket.alive:
                message = socket.get(0.2)
                if isinstance(message, dict):
                    kind, data, matched = _message_parts(message, prompt_id)
                    if matched:
                        if kind == "progress":
                            event = _progress_event(data)
                            if event is not None:
                                events.append(event)
                        elif kind == "execution_cached":
                            cached.update(_node_ids(data.get("nodes")))
                        elif kind == "execution_success":
                            saw_success = True
                            done = True
                        elif kind == "execution_error":
                            error_text = _error_text(data)
                            done = True
            else:
                time.sleep(0.05)
            now = time.monotonic()
            if done or now >= next_history:
                next_history = now + 0.25
                entry = _fetch_history(client, prompt_id)
                if entry is not None:
                    cached.update(_cached_from_history(entry))
                    finished, success = history_finished(entry)
                    # While the socket is alive, keep reading it in order so a
                    # history row written before the last progress event cannot
                    # end the run early. History is the backstop once the socket dies.
                    socket_alive = socket is not None and socket.alive
                    if finished and not socket_alive:
                        done = True
                        saw_success = success
                        if not success and error_text is None:
                            error_text = _error_from_history(entry)
        if not done:
            client.interrupt()
            raise ComfyBenchError(f"timed out after {timeout_s:g}s waiting for case {case_id}")
        entry = _fetch_history(client, prompt_id)
        server_elapsed = _server_elapsed(entry) if entry else None
        if entry is not None:
            cached.update(_cached_from_history(entry))
            finished, success = history_finished(entry)
            if finished:
                saw_success = success
                if not success and error_text is None:
                    error_text = _error_from_history(entry)
    finally:
        monitor.stop()
    wall_s = round(time.perf_counter() - t0, 6)
    hits = heavy_cached_nodes(workflow, cached)
    metrics = progress_metrics(events, t0=t0, sampler_ids=sampler_ids)
    cached_run = bool(hits)
    if not saw_success:
        valid = False
        reason = "error"
        error_text = error_text or "the server reported an execution error"
    elif cached_run:
        valid = False
        reason = "cached"
    else:
        valid = True
        reason = None
    return _Once(
        wall_s=wall_s,
        server_elapsed_s=server_elapsed,
        metrics=metrics,
        cached=cached_run,
        cached_nodes=sorted(hits),
        valid=valid,
        invalid_reason=reason,
        error=safe_error_message(error_text) if error_text else None,
        vram=monitor.report(),
    )


def _blank_result(*, suite, models, environment, warmup, timed, seed, synthetic) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "comfy_bench_version": __version__,
        "kind": "synthetic_example" if synthetic else "measured",
        "synthetic": synthetic,
        "label": SYNTHETIC_LABEL if synthetic else MEASURED_LABEL,
        "status": "complete",
        "error": None,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "suite": {
            "id": suite.id,
            "title": suite.title,
            "description": suite.description,
            "seed": seed,
            "warmup": warmup,
            "runs": timed,
        },
        "environment": environment,
        "models": [_public_model(model) for model in models],
        "cases": [],
        "not_run": [],
    }


def _public_model(model: ResolvedModel) -> dict:
    return {
        "slot": model.slot,
        "kind": model.kind,
        "comfyui_name": model.comfyui_name,
        "filename": model.filename,
        "size_bytes": model.size_bytes,
        "sha256": model.sha256,
        "sha256_computed": model.sha256_computed,
    }


def _public_run(index: int, outcome: _Once) -> dict:
    return {
        "index": index,
        "wall_s": outcome.wall_s,
        "server_elapsed_s": outcome.server_elapsed_s,
        "it_per_s": outcome.metrics["it_per_s"],
        "time_to_first_step_s": outcome.metrics["time_to_first_step_s"],
        "steps_completed": outcome.metrics["steps_completed"],
        "steps_total": outcome.metrics["steps_total"],
        "samplers": outcome.metrics["samplers"],
        "cached": outcome.cached,
        "cached_nodes": outcome.cached_nodes,
        "valid": outcome.valid,
        "invalid_reason": outcome.invalid_reason,
        "error": outcome.error,
        "vram": outcome.vram,
    }


def _summarize(runs: list[dict]) -> dict:
    valid = [run for run in runs if run.get("valid")]

    def column(name: str):
        return summarize([run.get(name) for run in valid])

    return {
        "valid_runs": len(valid),
        "wall_s": column("wall_s"),
        "it_per_s": column("it_per_s"),
        "time_to_first_step_s": column("time_to_first_step_s"),
        "peak_vram_bytes": summarize(
            [(run.get("vram") or {}).get("peak_used_bytes") for run in valid]
        ),
    }


def _select_cases(suite: Suite, wanted: list[str] | None):
    if not wanted:
        return list(suite.cases)
    by_id = {case.id: case for case in suite.cases}
    chosen = []
    for case_id in wanted:
        if case_id not in by_id:
            raise ComfyBenchError(f"suite {suite.id} has no case {case_id!r}")
        chosen.append(by_id[case_id])
    return chosen


def _check_counts(warmup: int, timed: int, seed: int, timeout_s: float, interval: float) -> None:
    for label, value, low, high in (
        ("warmup", warmup, 0, 100),
        ("runs", timed, 1, 100),
        ("seed", seed, 0, 2**63 - 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ComfyBenchError(f"{label} is out of range")
    if not isinstance(timeout_s, (int, float)) or isinstance(timeout_s, bool) or not 0 < timeout_s <= 86400:
        raise ComfyBenchError("timeout is out of range")
    if not isinstance(interval, (int, float)) or isinstance(interval, bool) or not 0.05 <= interval <= 30:
        raise ComfyBenchError("poll interval is out of range")


def _check_nodes(client: ComfyClient, suite: Suite) -> None:
    missing = []
    for class_type, case_ids in sorted(required_nodes(suite).items()):
        payload = client.object_info(class_type, timeout=30)
        if not node_is_present(payload, class_type):
            missing.append(f"{class_type} (cases: {', '.join(case_ids)})")
    if missing:
        raise ComfyBenchError(
            "ComfyUI is missing nodes this suite needs: "
            + "; ".join(missing)
            + ". comfy-bench does not install nodes."
        )


def _wait_until_idle(client: ComfyClient, timeout_s: float, case_id: str) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        payload = client.queue(timeout=10)
        if queue_depth(payload) == 0:
            return
        if time.monotonic() >= deadline:
            raise ComfyBenchError(
                f"case {case_id} did not start because the server queue was not empty"
            )
        time.sleep(0.2)


def _probe_factory(client: ComfyClient, device_index: int | None, tools: ToolPresence):
    def probe() -> Sample:
        sample = Sample()
        try:
            stats = client.system_stats(timeout=2)
        except ComfyBenchError:
            stats = None
        if isinstance(stats, dict):
            used, total, torch_used = memory_from_system_stats(stats)
            sample.system_used = used
            sample.system_total = total
            sample.torch_used = torch_used
        if tools.nvidia_smi:
            sample.nvidia_used = query_nvidia_smi(device_index)
        if tools.rocm_smi:
            sample.rocm_used = query_rocm_smi(device_index)
        return sample

    return probe


def _message_parts(message: dict, prompt_id: str) -> tuple[str, dict, bool]:
    kind = message.get("type")
    data = message.get("data") if isinstance(message.get("data"), dict) else {}
    if not isinstance(kind, str):
        return "", data, False
    pid = data.get("prompt_id")
    if pid is not None and pid != prompt_id:
        return kind, data, False
    return kind, data, True


def _progress_event(data: dict) -> ProgressEvent | None:
    node = data.get("node")
    value = data.get("value")
    maximum = data.get("max")
    if node is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    max_value = float(maximum) if isinstance(maximum, (int, float)) and not isinstance(maximum, bool) else 0.0
    return ProgressEvent(node=str(node), value=float(value), maximum=max_value, t=time.perf_counter())


def _node_ids(values) -> set[str]:
    if not isinstance(values, list):
        return set()
    return {str(item) for item in values}


def _fetch_history(client: ComfyClient, prompt_id: str) -> dict | None:
    try:
        payload = client.history(prompt_id, timeout=5)
    except ComfyBenchError:
        return None
    return history_entry(payload, prompt_id)


def _cached_from_history(entry: dict) -> set[str]:
    found: set[str] = set()
    for kind, data in iter_history_messages(entry):
        if kind == "execution_cached":
            found.update(_node_ids(data.get("nodes")))
    return found


def _server_elapsed(entry: dict) -> float | None:
    start = None
    end = None
    for kind, data in iter_history_messages(entry):
        stamp = data.get("timestamp")
        if isinstance(stamp, bool) or not isinstance(stamp, (int, float)):
            continue
        if kind == "execution_start":
            start = float(stamp)
        elif kind == "execution_success":
            end = float(stamp)
    if start is None or end is None or end < start:
        return None
    seconds = (end - start) / 1000.0
    if seconds > 86400:
        return None
    return round(seconds, 6)


def _error_from_history(entry: dict) -> str:
    for kind, data in iter_history_messages(entry):
        if kind == "execution_error":
            return _error_text(data)
    return "the server reported an execution error"


def _error_text(data: dict) -> str:
    parts: list[str] = []
    class_type = data.get("node_type")
    exc_type = data.get("exception_type")
    message = data.get("exception_message")
    if isinstance(class_type, str) and class_type.isidentifier():
        parts.append(class_type)
    if isinstance(exc_type, str) and exc_type.isidentifier():
        parts.append(exc_type)
    if isinstance(message, str) and message.strip():
        parts.append(safe_error_message(message))
    return safe_error_message(" ".join(parts) or "execution failed")


def _fragments_from_stats(stats: dict) -> list[str]:
    """Strings seen on the server that a report must not repeat."""
    fragments: list[str] = []
    system = stats.get("system") if isinstance(stats.get("system"), dict) else {}
    argv = system.get("argv")
    if isinstance(argv, list):
        for arg in argv:
            if isinstance(arg, str) and _sensitive_fragment(arg):
                fragments.append(arg)
    for key, value in system.items():
        if key == "argv":
            continue
        if isinstance(value, str) and _sensitive_fragment(value):
            fragments.append(value)
    devices = stats.get("devices") if isinstance(stats.get("devices"), list) else []
    for device in devices:
        if not isinstance(device, dict):
            continue
        name = device.get("name")
        # The GPU name is allowed only after it passes the plain-name check.
        # A path-like device string is forbidden outright.
        if isinstance(name, str) and _sensitive_fragment(name):
            fragments.append(name)
    return fragments


def _sensitive_fragment(value: str) -> bool:
    if len(value) < 4:
        return False
    if "/" in value or "\\" in value or "://" in value:
        return True
    return re.search(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", value) is not None


def _reject_fragments(text: str, fragments: list[str]) -> None:
    assert_report_text_is_shareable(text)
    for fragment in fragments:
        if fragment and fragment in text:
            raise ComfyBenchError(
                "refusing to write the report because it contained a local path or address"
            )


def _stderr(message: str) -> None:
    print(message, file=sys.stderr)
