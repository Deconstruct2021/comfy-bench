"""Command line for comfy-bench.

`run` talks to one local ComfyUI server. `compare` only reads result files
already on this machine. Neither command contacts any other host.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from comfy_bench import __version__
from comfy_bench.compare import compare_results
from comfy_bench.errors import ComfyBenchError
from comfy_bench.privacy import safe_error_message
from comfy_bench.runner import RunOptions, run_benchmark


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="comfy-bench",
        description="Benchmark a local ComfyUI server and compare result files.",
    )
    parser.add_argument("--version", action="version", version=f"comfy-bench {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a suite against a local ComfyUI server")
    run.add_argument("--url", required=True, help="base URL of a running ComfyUI server")
    run.add_argument("--suite", required=True, help="bundled suite id, or a directory with suite.json")
    run.add_argument("--config", type=Path, help="JSON file mapping model slots to local files")
    run.add_argument(
        "--output-dir",
        type=Path,
        default=Path("comfy-bench-out"),
        help="directory for result.json, result.md, and result.html (default: comfy-bench-out)",
    )
    run.add_argument("--warmup", type=int, help="warm-up runs to discard (default: suite value)")
    run.add_argument("--runs", type=int, help="timed runs to keep (default: suite value)")
    run.add_argument("--seed", type=int, help="fixed seed (default: suite value)")
    run.add_argument("--timeout", type=float, help="seconds to wait for each run")
    run.add_argument(
        "--poll-interval",
        type=float,
        help="seconds between VRAM samples (default: suite value, usually 0.2)",
    )
    run.add_argument(
        "--hash-models",
        action="store_true",
        help="sha256 the local model files named in the config and record the digest",
    )
    run.add_argument(
        "--redact-gpu",
        action="store_true",
        help="omit the GPU name reported by the server",
    )
    run.add_argument(
        "--case",
        action="append",
        dest="cases",
        help="run only this case id (repeat for several). Default: every case in the suite",
    )
    run.set_defaults(func=_cmd_run)

    compare = sub.add_parser("compare", help="merge result JSON files into one table")
    compare.add_argument("results", nargs="+", type=Path, help="result.json files from comfy-bench run")
    compare.add_argument(
        "--output-dir",
        type=Path,
        default=Path("comfy-bench-compare"),
        help="directory for comparison.json, comparison.md, and comparison.html",
    )
    compare.set_defaults(func=_cmd_compare)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ComfyBenchError as exc:
        print(safe_error_message(str(exc), limit=500), file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception:
        print("internal error", file=sys.stderr)
        return 1


def _cmd_run(args: argparse.Namespace) -> int:
    options = RunOptions(
        url=args.url,
        suite=args.suite,
        config_path=args.config,
        output_dir=args.output_dir,
        warmup=args.warmup,
        runs=args.runs,
        seed=args.seed,
        timeout_s=args.timeout,
        hash_models=args.hash_models,
        redact_gpu=args.redact_gpu,
        poll_interval_s=args.poll_interval,
        cases=args.cases,
    )
    _result, code = run_benchmark(options)
    print(f"wrote {args.output_dir / 'result.json'}", file=sys.stderr)
    print(f"wrote {args.output_dir / 'result.md'}", file=sys.stderr)
    print(f"wrote {args.output_dir / 'result.html'}", file=sys.stderr)
    if code == 2:
        print(
            "timed runs were cached and excluded. Start ComfyUI with --cache-none and run again.",
            file=sys.stderr,
        )
    return code


def _cmd_compare(args: argparse.Namespace) -> int:
    compare_results(list(args.results), args.output_dir)
    print(f"wrote {args.output_dir / 'comparison.json'}", file=sys.stderr)
    print(f"wrote {args.output_dir / 'comparison.md'}", file=sys.stderr)
    print(f"wrote {args.output_dir / 'comparison.html'}", file=sys.stderr)
    return 0
