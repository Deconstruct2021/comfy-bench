"""Merge several result files into one comparison table.

Column labels are file names with the directory removed. A label that looks
like a path or an address is replaced with result-N. Result files that
already contain a path or an address are refused.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from comfy_bench import __version__
from comfy_bench.errors import ComfyBenchError
from comfy_bench.privacy import assert_report_text_is_shareable, find_privacy_issues
from comfy_bench.recording import SCHEMA_VERSION, SYNTHETIC_LABEL
from comfy_bench.report import dumps, _esc

_LABEL = re.compile(r"[A-Za-z0-9._-]{1,80}")


def compare_results(paths: list[Path], output_dir: Path) -> dict:
    if len(paths) < 2:
        raise ComfyBenchError("compare needs at least two result files")
    columns = []
    case_order: list[str] = []
    seen_cases: set[str] = set()
    seen_labels: dict[str, int] = {}
    for index, path in enumerate(paths, start=1):
        result = _load_result(path)
        label = _unique_label(_safe_label(path.stem, index), seen_labels)
        columns.append({"label": label, "result": result})
        for case in result.get("cases") or []:
            case_id = case.get("id")
            if isinstance(case_id, str) and case_id not in seen_cases:
                seen_cases.add(case_id)
                case_order.append(case_id)
    rows = []
    for case_id in case_order:
        cells = []
        title = case_id
        for column in columns:
            case = _case_by_id(column["result"], case_id)
            if case is None:
                cells.append(None)
                continue
            if case.get("title"):
                title = case["title"]
            summary = case.get("summary") or {}
            cells.append(
                {
                    "wall_s_median": _median(summary, "wall_s"),
                    "wall_s_spread": _spread(summary, "wall_s"),
                    "it_per_s_median": _median(summary, "it_per_s"),
                    "time_to_first_step_s_median": _median(summary, "time_to_first_step_s"),
                    "peak_vram_bytes_median": _median(summary, "peak_vram_bytes"),
                    "valid_runs": summary.get("valid_runs"),
                }
            )
        rows.append({"case_id": case_id, "title": title, "cells": cells})
    payload = {
        "schema_version": SCHEMA_VERSION,
        "comfy_bench_version": __version__,
        "kind": "comparison",
        "synthetic": any(column["result"].get("synthetic") for column in columns),
        "label": "Comparison of comfy-bench result files.",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "columns": [_column_public(column) for column in columns],
        "rows": rows,
    }
    if payload["synthetic"]:
        payload["label"] = SYNTHETIC_LABEL + " " + payload["label"]
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "comparison.json": dumps(payload),
        "comparison.md": _markdown(payload),
        "comparison.html": _html(payload),
    }
    for name, text in files.items():
        assert_report_text_is_shareable(text)
        (output_dir / name).write_text(text, encoding="utf-8", newline="\n")
    return payload


def _load_result(path: Path) -> dict:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ComfyBenchError(f"could not read {path.name}") from exc
    try:
        assert_report_text_is_shareable(text)
    except ComfyBenchError as exc:
        raise ComfyBenchError(
            f"refusing to read {path.name} because it contains a local path or address"
        ) from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ComfyBenchError(f"{path.name} is not valid JSON") from exc
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
        raise ComfyBenchError(f"{path.name} is not a comfy-bench result")
    if data.get("kind") == "comparison":
        raise ComfyBenchError(f"{path.name} is a comparison, not a result")
    return data


def _safe_label(stem: str, index: int) -> str:
    if find_privacy_issues(stem) or not _LABEL.fullmatch(stem):
        return f"result-{index}"
    return stem


def _unique_label(label: str, seen: dict[str, int]) -> str:
    seen[label] = seen.get(label, 0) + 1
    if seen[label] == 1:
        return label
    candidate = f"{label}-{seen[label]}"
    if _LABEL.fullmatch(candidate):
        return candidate
    return f"result-{seen[label]}"


def _case_by_id(result: dict, case_id: str) -> dict | None:
    for case in result.get("cases") or []:
        if isinstance(case, dict) and case.get("id") == case_id:
            return case
    return None


def _median(summary: dict, key: str):
    stat = summary.get(key)
    if not isinstance(stat, dict):
        return None
    return stat.get("median")


def _spread(summary: dict, key: str):
    stat = summary.get(key)
    if not isinstance(stat, dict):
        return None
    return stat.get("spread")


def _column_public(column: dict) -> dict:
    result = column["result"]
    env = result.get("environment") or {}
    models = []
    for model in result.get("models") or []:
        if not isinstance(model, dict):
            continue
        models.append(
            {
                "slot": model.get("slot"),
                "filename": model.get("filename"),
                "sha256": model.get("sha256") if model.get("sha256_computed") else None,
            }
        )
    return {
        "label": column["label"],
        "synthetic": bool(result.get("synthetic")),
        "status": result.get("status"),
        "accelerator": env.get("accelerator"),
        "gpu_name": env.get("gpu_name"),
        "gpu_name_redacted": bool(env.get("gpu_name_redacted")),
        "comfyui_version": env.get("comfyui_version"),
        "pytorch_version": env.get("pytorch_version"),
        "models": models,
    }


def _markdown(payload: dict) -> str:
    lines = []
    if payload.get("synthetic"):
        lines.append(f"> **{payload.get('label')}**")
        lines.append("")
    lines.append("# comfy-bench comparison")
    lines.append("")
    lines.append(payload.get("label") or "")
    lines.append("")
    lines.append("| Label | Accelerator | GPU | ComfyUI | PyTorch | Synthetic |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for column in payload["columns"]:
        lines.append(
            "| "
            + " | ".join(
                _cell(column.get(key))
                for key in (
                    "label",
                    "accelerator",
                    "gpu_name",
                    "comfyui_version",
                    "pytorch_version",
                    "synthetic",
                )
            )
            + " |"
        )
    lines.append("")
    header = ["Case"]
    for column in payload["columns"]:
        header.extend(
            [
                f"{column['label']} wall median (s)",
                f"{column['label']} wall spread",
                f"{column['label']} it/s",
                f"{column['label']} peak VRAM (bytes)",
                f"{column['label']} valid runs",
            ]
        )
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for row in payload["rows"]:
        values = [_cell(row["case_id"])]
        for cell in row["cells"]:
            if cell is None:
                values.extend(["unavailable"] * 5)
            else:
                values.extend(
                    [
                        _cell(cell.get("wall_s_median")),
                        _cell(cell.get("wall_s_spread")),
                        _cell(cell.get("it_per_s_median")),
                        _cell(cell.get("peak_vram_bytes_median")),
                        _cell(cell.get("valid_runs")),
                    ]
                )
        lines.append("| " + " | ".join(values) + " |")
    lines.append("")
    lines.append(
        "Spread is the interquartile range of valid timed runs. "
        "Cached runs are already excluded from those medians."
    )
    lines.append("")
    return "\n".join(lines)


def _html(payload: dict) -> str:
    banner = ""
    if payload.get("synthetic"):
        banner = f'<p class="banner">{_esc(payload.get("label"))}</p>'
    head = "".join(
        "<tr>"
        + "".join(f"<td>{_esc(column.get(key))}</td>" for key in (
            "label",
            "accelerator",
            "gpu_name",
            "comfyui_version",
            "pytorch_version",
            "synthetic",
        ))
        + "</tr>"
        for column in payload["columns"]
    )
    body = []
    for row in payload["rows"]:
        cells = [f"<th>{_esc(row['case_id'])}</th>"]
        for cell in row["cells"]:
            if cell is None:
                cells.append('<td colspan="5">unavailable</td>')
            else:
                for key in (
                    "wall_s_median",
                    "wall_s_spread",
                    "it_per_s_median",
                    "peak_vram_bytes_median",
                    "valid_runs",
                ):
                    cells.append(f"<td>{_esc(cell.get(key))}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    metric_heads = []
    for column in payload["columns"]:
        for suffix in ("wall median (s)", "wall spread", "it/s", "peak VRAM", "valid runs"):
            metric_heads.append(f"<th>{_esc(column['label'])} {_esc(suffix)}</th>")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>comfy-bench comparison</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 1.5rem auto; max-width: 72rem; padding: 0 1rem; color: #1b1b1b; }}
table {{ border-collapse: collapse; width: 100%; margin: 0.75rem 0 1.25rem; }}
th, td {{ border: 1px solid #ccc; padding: 0.35rem 0.5rem; text-align: left; vertical-align: top; }}
th {{ background: #f4f4f4; }}
.banner {{ background: #fff3bf; border: 1px solid #e6b800; padding: 0.75rem 1rem; font-weight: 700; }}
</style>
</head>
<body>
{banner}
<h1>comfy-bench comparison</h1>
<p>{_esc(payload.get("label"))}</p>
<table>
<thead><tr><th>Label</th><th>Accelerator</th><th>GPU</th><th>ComfyUI</th><th>PyTorch</th><th>Synthetic</th></tr></thead>
<tbody>{head}</tbody>
</table>
<table>
<thead><tr><th>Case</th>{"".join(metric_heads)}</tr></thead>
<tbody>{"".join(body)}</tbody>
</table>
<p>Spread is the interquartile range of valid timed runs. Cached runs are already excluded from those medians.</p>
</body>
</html>
"""


def _cell(value) -> str:
    if value is None:
        return "unavailable"
    return str(value).replace("|", "\\|").replace("\n", " ")
