from comfy_bench.vram import (
    Sample,
    VramMonitor,
    memory_from_system_stats,
    nvidia_used_bytes,
    parse_nvidia_smi,
    parse_rocm_smi,
    rocm_used_bytes,
)


def test_nvidia_smi_csv_is_mebibytes():
    text = "0, 512, 8192\n1, 10, 8192\n"
    assert parse_nvidia_smi(text) == [(0, 512, 8192), (1, 10, 8192)]
    assert nvidia_used_bytes(text, 1) == 10 * 1024 * 1024
    assert nvidia_used_bytes("not a gpu", 0) is None


def test_rocm_smi_text_and_json_are_bytes():
    text = "\n".join(
        [
            "GPU[0] : VRAM Total Memory (B): 1000",
            "GPU[0] : VRAM Total Used Memory (B): 250",
            "GPU[1] : VRAM Total Used Memory (B): 80",
        ]
    )
    assert rocm_used_bytes(text, 0) == 250
    assert rocm_used_bytes(text, 1) == 80
    payload = '{"card0": {"VRAM Total Used Memory (B)": "400", "VRAM Total Memory (B)": "800"}}'
    parsed = parse_rocm_smi(payload)
    assert parsed[0][0] == 0
    assert parsed[0][1] == 400


def test_system_stats_used_ignores_free_above_total():
    stats = {
        "devices": [
            {"vram_total": 1000, "vram_free": 250, "torch_vram_total": 1000, "torch_vram_free": 400}
        ]
    }
    assert memory_from_system_stats(stats) == (750, 1000, 600)
    assert memory_from_system_stats({"devices": [{"vram_total": 10, "vram_free": 50}]})[0] is None
    assert memory_from_system_stats({}) == (None, None, None)


def test_monitor_headline_prefers_driver_tool():
    samples = [
        Sample(system_used=10, system_total=100, nvidia_used=30),
        Sample(system_used=20, nvidia_used=40),
    ]

    def probe():
        return samples.pop(0)

    monitor = VramMonitor(probe, 0.05)
    monitor.start()
    monitor.stop()
    report = monitor.report()
    assert report["source"] == "nvidia-smi"
    assert report["peak_used_bytes"] == 40
    assert report["system_stats_peak_used_bytes"] == 20
    assert report["nvidia_smi_peak_used_bytes"] == 40


def test_monitor_without_samples_is_unavailable():
    monitor = VramMonitor(lambda: Sample(), 0.05)
    monitor.start()
    monitor.stop()
    report = monitor.report()
    assert report["source"] == "unavailable"
    assert report["peak_used_bytes"] is None
