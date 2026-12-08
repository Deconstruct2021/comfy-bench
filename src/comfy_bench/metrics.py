"""Turn sampler progress events into it/s and time-to-first-step.

Times are seconds on the same monotonic clock the caller used for ``t0``,
the instant just before the prompt was submitted.
"""

from __future__ import annotations

from dataclasses import dataclass

from comfy_bench.stats import _round

SAMPLER_CLASSES = frozenset(
    {
        "KSampler",
        "KSamplerAdvanced",
        "SamplerCustom",
        "SamplerCustomAdvanced",
    }
)

# Nodes whose presence in execution_cached means the timed work did not run.
TIMED_NODE_CLASSES = SAMPLER_CLASSES | frozenset(
    {
        "VAEDecode",
        "VAEDecodeTiled",
        "VAEEncode",
        "VAEEncodeTiled",
        "ImageUpscaleWithModel",
    }
)


@dataclass(frozen=True)
class ProgressEvent:
    node: str
    value: float
    maximum: float
    t: float


def sampler_node_ids(workflow: dict) -> set[str]:
    found: set[str] = set()
    for node_id, node in workflow.items():
        if not isinstance(node, dict):
            continue
        if node.get("class_type") in SAMPLER_CLASSES:
            found.add(str(node_id))
    return found


def heavy_cached_nodes(workflow: dict, cached_ids: set[str]) -> list[str]:
    """Node ids of timed work that the server says it did not recompute."""
    hits: list[str] = []
    for node_id, node in workflow.items():
        if str(node_id) not in cached_ids:
            continue
        if isinstance(node, dict) and node.get("class_type") in TIMED_NODE_CLASSES:
            hits.append(str(node_id))
    return hits


def progress_metrics(
    events: list[ProgressEvent],
    *,
    t0: float,
    sampler_ids: set[str],
) -> dict:
    """Sampler it/s, time to first step, and step counts.

    it/s pools every sampler that emitted at least two increasing samples:
    (last value - first value) / (last time - first time), summed across
    samplers. Time spent before the first event of a sampler, and time
    between samplers, is not part of the denominator.
    """
    grouped: dict[str, list[ProgressEvent]] = {}
    for event in events:
        if sampler_ids and event.node not in sampler_ids:
            continue
        grouped.setdefault(event.node, []).append(event)

    first_step_t: float | None = None
    steps_completed = 0.0
    steps_total = 0.0
    busy_steps = 0.0
    busy_time = 0.0
    per_node: list[dict] = []

    for node_id in sorted(grouped):
        samples = sorted(grouped[node_id], key=lambda item: (item.t, item.value))
        last = samples[-1]
        steps_completed += last.value
        steps_total += last.maximum if last.maximum else last.value
        for sample in samples:
            if sample.value >= 1 and (first_step_t is None or sample.t < first_step_t):
                first_step_t = sample.t
        node_rate: float | None = None
        if len(samples) >= 2 and samples[-1].t > samples[0].t and samples[-1].value > samples[0].value:
            span = samples[-1].t - samples[0].t
            delta = samples[-1].value - samples[0].value
            node_rate = delta / span
            busy_steps += delta
            busy_time += span
        per_node.append(
            {
                "node": node_id,
                "steps_completed": _num(last.value),
                "steps_total": _num(last.maximum if last.maximum else last.value),
                "it_per_s": _round(node_rate) if node_rate is not None else None,
            }
        )

    it_per_s = busy_steps / busy_time if busy_time > 0 else None
    time_to_first = first_step_t - t0 if first_step_t is not None else None
    return {
        "it_per_s": _round(it_per_s) if it_per_s is not None else None,
        "time_to_first_step_s": _round(time_to_first) if time_to_first is not None else None,
        "steps_completed": _num(steps_completed),
        "steps_total": _num(steps_total),
        "samplers": per_node,
    }


def _num(value: float) -> int | float:
    rounded = round(value, 6)
    if float(rounded).is_integer():
        return int(rounded)
    return rounded
