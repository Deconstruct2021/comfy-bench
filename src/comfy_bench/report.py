"""JSON, Markdown, and one self-contained HTML file for a result or comparison.

Nothing is fetched when the HTML is opened. There are no images, fonts, or
scripts, and no links off the page.
"""

from __future__ import annotations

import json
from pathlib import Path

from comfy_bench import __version__
from comfy_bench.privacy import assert_report_text_is_shareable
from comfy_bench.recording import (
    LIMITS,
    MEASURED_LABEL,
    NEVER_RECORDED,
    RECORDED,
    SYNTHETIC_LABEL,
)

RESULT_FILES = ("result.json", "result.md", "result.html")


def dumps(payload: dict) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=True, allow_nan=False) + "\n"


def write_result(payload: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    files = {
        "result.json": dumps(payload),
        "result.md": render_markdown(payload),
        "result.html": render_html(payload),
    }
    for name, text in files.items():
        assert_report_text_is_shareable(text)
        (directory / name).write_text(text, encoding="utf-8", newline="\n")


def render_markdown(result: dict) -> str:
    lines: list[str] = []
    if result.get("synthetic"):
        lines.append(f"> **{SYNTHETIC_LABEL}**")
        lines.append("")
    lines.append(f"# comfy-bench {result.get('suite', {}).get('title', 'report')}")
    lines.append("")
    lines.append(result.get("label") or MEASURED_LABEL)
    lines.append("")
    lines.append(f"- Status: {result.get('status')}")
    lines.append(f"- comfy-bench: {result.get('comfy_bench_version')}")
    lines.append(f"- Created (UTC): {result.get('created_utc')}")
    if result.get("error"):
        lines.append(f"- Error: {result['error']}")
    lines.append("")
    lines.append("## Environment")
    lines.append("")
    env = result.get("environment") or {}
    lines.append("| Field | Value |")
    lines.append("| --- | --- |")
    for key in (
        "comfyui_version",
        "pytorch_version",
        "accelerator",
        "gpu_name",
        "gpu_name_redacted",
        "device_type",
        "device_index",
        "comfyui_os",
        "comfyui_python",
        "runner_os",
        "runner_os_release",
        "runner_arch",
        "runner_python",
    ):
        lines.append(f"| {key} | {_md(env.get(key))} |")
    tools = env.get("vram_tools") or {}
    lines.append(f"| nvidia_smi_on_path | {_md(tools.get('nvidia_smi'))} |")
    lines.append(f"| rocm_smi_on_path | {_md(tools.get('rocm_smi'))} |")
    lines.append("")
    lines.append("## Models")
    lines.append("")
    lines.append("| Slot | Kind | Server file name | Local file name | Size (bytes) | sha256 |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for model in result.get("models") or []:
        digest = model.get("sha256") if model.get("sha256_computed") else "not computed"
        lines.append(
            "| "
            + " | ".join(
                [
                    _md(model.get("slot")),
                    _md(model.get("kind")),
                    _md(model.get("comfyui_name")),
                    _md(model.get("filename")),
                    _md(model.get("size_bytes")),
                    _md(digest),
                ]
            )
            + " |"
        )
    lines.append("")
    suite = result.get("suite") or {}
    lines.append("## Suite")
    lines.append("")
    lines.append(
        f"{_md(suite.get('id'))}: warm-up {suite.get('warmup')} discarded, "
        f"timed runs {suite.get('runs')}, seed {suite.get('seed')}."
    )
    lines.append("")
    for case in result.get("cases") or []:
        lines.extend(_case_markdown(case))
    if result.get("not_run"):
        lines.append("## Not run")
        lines.append("")
        lines.append(", ".join(_md(item) for item in result["not_run"]))
        lines.append("")
    lines.extend(_contract_markdown())
    lines.append("")
    lines.append(f"comfy-bench {__version__}")
    lines.append("")
    return "\n".join(lines)


def render_html(result: dict) -> str:
    title = "comfy-bench report"
    banner = ""
    if result.get("synthetic"):
        title = "SYNTHETIC EXAMPLE - comfy-bench"
        banner = f'<p class="banner">{_esc(SYNTHETIC_LABEL)}</p>'
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{_esc(title)}</title>",
        f"<style>{_CSS}</style>",
        "</head>",
        "<body>",
        banner,
        f"<h1>{_esc(title)}</h1>",
        f"<p>{_esc(result.get('label') or MEASURED_LABEL)}</p>",
        "<table>",
        _row("Status", result.get("status")),
        _row("comfy-bench", result.get("comfy_bench_version")),
        _row("Created (UTC)", result.get("created_utc")),
        _row("Error", result.get("error")) if result.get("error") else "",
        "</table>",
        "<h2>Environment</h2>",
        _env_table(result.get("environment") or {}),
        "<h2>Models</h2>",
        _model_table(result.get("models") or []),
        "<h2>Cases</h2>",
    ]
    suite = result.get("suite") or {}
    parts.append(
        "<p>"
        + _esc(
            f"Suite {suite.get('id')}: warm-up {suite.get('warmup')} discarded, "
            f"timed runs {suite.get('runs')}, seed {suite.get('seed')}."
        )
        + "</p>"
    )
    for case in result.get("cases") or []:
        parts.append(_case_html(case))
    if result.get("not_run"):
        parts.append("<h2>Not run</h2><p>" + _esc(", ".join(result["not_run"])) + "</p>")
    parts.append(_contract_html())
    parts.append(f"<footer>comfy-bench {_esc(__version__)}</footer>")
    parts.append("</body></html>")
    return "\n".join(part for part in parts if part) + "\n"


def _case_markdown(case: dict) -> list[str]:
    summary = case.get("summary") or {}
    lines = [
        f"## {case.get('title')} (`{case.get('id')}`)",
        "",
        case.get("description") or "",
        "",
        f"Valid timed runs: {summary.get('valid_runs')}. "
        f"Warm-up discarded: {case.get('warmup_discarded')}. "
        f"Warm-up cached: {case.get('warmup_cached')}.",
        "",
    ]
    for note in case.get("notes") or []:
        lines.append(f"- {_md(note)}")
    if case.get("notes"):
        lines.append("")
    lines.append("| Metric | Median | Spread (IQR) | Min | Max |")
    lines.append("| --- | --- | --- | --- | --- |")
    for key, label in (
        ("wall_s", "Wall time (s)"),
        ("it_per_s", "Sampler it/s"),
        ("time_to_first_step_s", "Time to first step (s)"),
        ("peak_vram_bytes", "Peak VRAM (bytes)"),
    ):
        stat = summary.get(key) or {}
        lines.append(
            f"| {label} | {_md(stat.get('median'))} | {_md(stat.get('spread'))} | "
            f"{_md(stat.get('min'))} | {_md(stat.get('max'))} |"
        )
    lines.append("")
    lines.append("| Run | Valid | Cached | Wall (s) | it/s | First step (s) | Peak VRAM | Source |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for run in case.get("runs") or []:
        vram = run.get("vram") or {}
        lines.append(
            "| "
            + " | ".join(
                [
                    _md(run.get("index")),
                    _md(run.get("valid")),
                    _md(run.get("cached")),
                    _md(run.get("wall_s")),
                    _md(run.get("it_per_s")),
                    _md(run.get("time_to_first_step_s")),
                    _md(vram.get("peak_used_bytes")),
                    _md(vram.get("source")),
                ]
            )
            + " |"
        )
    lines.append("")
    return lines


def _case_html(case: dict) -> str:
    summary = case.get("summary") or {}
    rows = []
    for key, label in (
        ("wall_s", "Wall time (s)"),
        ("it_per_s", "Sampler it/s"),
        ("time_to_first_step_s", "Time to first step (s)"),
        ("peak_vram_bytes", "Peak VRAM (bytes)"),
    ):
        stat = summary.get(key) or {}
        rows.append(
            "<tr>"
            f"<th>{_esc(label)}</th>"
            f"<td>{_esc(stat.get('median'))}</td>"
            f"<td>{_esc(stat.get('spread'))}</td>"
            f"<td>{_esc(stat.get('min'))}</td>"
            f"<td>{_esc(stat.get('max'))}</td>"
            "</tr>"
        )
    run_rows = []
    for run in case.get("runs") or []:
        vram = run.get("vram") or {}
        run_rows.append(
            "<tr>"
            + "".join(
                f"<td>{_esc(value)}</td>"
                for value in (
                    run.get("index"),
                    run.get("valid"),
                    run.get("cached"),
                    run.get("wall_s"),
                    run.get("it_per_s"),
                    run.get("time_to_first_step_s"),
                    vram.get("peak_used_bytes"),
                    vram.get("source"),
                )
            )
            + "</tr>"
        )
    notes = "".join(f"<li>{_esc(note)}</li>" for note in case.get("notes") or [])
    return (
        f"<h3>{_esc(case.get('title'))} <code>{_esc(case.get('id'))}</code></h3>"
        f"<p>{_esc(case.get('description') or '')}</p>"
        f"<p>Valid timed runs: {_esc(summary.get('valid_runs'))}. "
        f"Warm-up discarded: {_esc(case.get('warmup_discarded'))}. "
        f"Warm-up cached: {_esc(case.get('warmup_cached'))}.</p>"
        + (f"<ul>{notes}</ul>" if notes else "")
        + "<table><thead><tr><th>Metric</th><th>Median</th><th>Spread (IQR)</th>"
        "<th>Min</th><th>Max</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
        + "<table><thead><tr><th>Run</th><th>Valid</th><th>Cached</th><th>Wall (s)</th>"
        "<th>it/s</th><th>First step (s)</th><th>Peak VRAM</th><th>Source</th></tr></thead><tbody>"
        + "".join(run_rows)
        + "</tbody></table>"
    )


def _contract_markdown() -> list[str]:
    lines = ["## Recorded data", ""]
    for item in RECORDED:
        lines.append(f"- {item}")
    lines.extend(["", "## Never recorded", ""])
    for item in NEVER_RECORDED:
        lines.append(f"- {item}")
    lines.extend(["", "## Limits", ""])
    for item in LIMITS:
        lines.append(f"- {item}")
    return lines


def _contract_html() -> str:
    def items(values: tuple[str, ...]) -> str:
        return "<ul>" + "".join(f"<li>{_esc(item)}</li>" for item in values) + "</ul>"

    return (
        "<h2>Recorded data</h2>"
        + items(RECORDED)
        + "<h2>Never recorded</h2>"
        + items(NEVER_RECORDED)
        + "<h2>Limits</h2>"
        + items(LIMITS)
    )


def _env_table(env: dict) -> str:
    tools = env.get("vram_tools") or {}
    rows = [
        _row(key, env.get(key))
        for key in (
            "comfyui_version",
            "pytorch_version",
            "accelerator",
            "gpu_name",
            "gpu_name_redacted",
            "device_type",
            "device_index",
            "comfyui_os",
            "comfyui_python",
            "runner_os",
            "runner_os_release",
            "runner_arch",
            "runner_python",
        )
    ]
    rows.append(_row("nvidia_smi_on_path", tools.get("nvidia_smi")))
    rows.append(_row("rocm_smi_on_path", tools.get("rocm_smi")))
    return "<table>" + "".join(rows) + "</table>"


def _model_table(models: list) -> str:
    head = (
        "<tr><th>Slot</th><th>Kind</th><th>Server file name</th>"
        "<th>Local file name</th><th>Size (bytes)</th><th>sha256</th></tr>"
    )
    body = []
    for model in models:
        digest = model.get("sha256") if model.get("sha256_computed") else "not computed"
        body.append(
            "<tr>"
            + "".join(
                f"<td>{_esc(value)}</td>"
                for value in (
                    model.get("slot"),
                    model.get("kind"),
                    model.get("comfyui_name"),
                    model.get("filename"),
                    model.get("size_bytes"),
                    digest,
                )
            )
            + "</tr>"
        )
    return "<table><thead>" + head + "</thead><tbody>" + "".join(body) + "</tbody></table>"


def _row(label, value) -> str:
    return f"<tr><th>{_esc(label)}</th><td>{_esc(value)}</td></tr>"


def _esc(value) -> str:
    if value is None:
        return "unavailable"
    text = str(value)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _md(value) -> str:
    if value is None:
        return "unavailable"
    return str(value).replace("|", "\\|").replace("\n", " ")


_CSS = """
body { font-family: system-ui, sans-serif; margin: 1.5rem auto; max-width: 64rem;
       line-height: 1.45; padding: 0 1rem; color: #1b1b1b; background: #fff; }
h1, h2, h3 { line-height: 1.2; }
table { border-collapse: collapse; width: 100%; margin: 0.5rem 0 1.25rem; }
th, td { border: 1px solid #ccc; padding: 0.35rem 0.5rem; text-align: left; vertical-align: top; }
th { background: #f4f4f4; }
code { font-family: ui-monospace, monospace; }
.banner { background: #fff3bf; border: 1px solid #e6b800; padding: 0.75rem 1rem; font-weight: 700; }
footer { margin-top: 2rem; color: #444; }
"""
