from comfy_bench.metrics import ProgressEvent, heavy_cached_nodes, progress_metrics
from comfy_bench.stats import median, percentile, summarize


def test_percentile_type7_even_count():
    values = [1.0, 2.0, 3.0, 4.0]
    assert percentile(values, 50) == 2.5
    assert percentile(values, 25) == 1.75
    assert percentile(values, 75) == 3.25
    summary = summarize(values)
    assert summary["median"] == 2.5
    assert summary["spread"] == 1.5
    assert summary["min"] == 1
    assert summary["max"] == 4
    assert summary["n"] == 4


def test_single_sample_spread_is_zero():
    summary = summarize([5])
    assert summary["median"] == 5
    assert summary["spread"] == 0
    assert median([5]) == 5


def test_summarize_skips_missing_values():
    assert summarize([None, None]) is None
    summary = summarize([None, 2.0, 4.0])
    assert summary["n"] == 2
    assert summary["median"] == 3


def test_it_per_s_excludes_gap_between_samplers():
    events = [
        ProgressEvent("3", 1, 2, 1.0),
        ProgressEvent("3", 2, 2, 2.0),
        ProgressEvent("12", 1, 3, 5.0),
        ProgressEvent("12", 3, 3, 7.0),
    ]
    metrics = progress_metrics(events, t0=0.0, sampler_ids={"3", "12"})
    # 1 step in 1s, plus 2 steps in 2s => 3 steps / 3s.
    assert metrics["it_per_s"] == 1
    assert metrics["time_to_first_step_s"] == 1
    assert metrics["steps_completed"] == 5
    assert metrics["steps_total"] == 5
    assert metrics["samplers"][0]["it_per_s"] == 1
    assert metrics["samplers"][1]["it_per_s"] == 1


def test_one_progress_event_has_no_rate():
    events = [ProgressEvent("3", 1, 4, 2.0)]
    metrics = progress_metrics(events, t0=1.0, sampler_ids={"3"})
    assert metrics["it_per_s"] is None
    assert metrics["time_to_first_step_s"] == 1
    assert metrics["steps_completed"] == 1


def test_non_sampler_progress_is_ignored():
    events = [
        ProgressEvent("8", 1, 2, 1.0),
        ProgressEvent("8", 2, 2, 2.0),
    ]
    metrics = progress_metrics(events, t0=0.0, sampler_ids={"3"})
    assert metrics["it_per_s"] is None
    assert metrics["time_to_first_step_s"] is None


def test_heavy_cache_detects_sampler_and_ignores_clip():
    workflow = {
        "3": {"class_type": "KSampler", "inputs": {}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {}},
        "8": {"class_type": "VAEDecode", "inputs": {}},
    }
    assert heavy_cached_nodes(workflow, {"6"}) == []
    assert heavy_cached_nodes(workflow, {"3", "6"}) == ["3"]
    assert heavy_cached_nodes(workflow, {"8"}) == ["8"]
