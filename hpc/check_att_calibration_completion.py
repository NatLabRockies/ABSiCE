#!/usr/bin/env python3
"""Report calibration scenarios with missing model or consumer result files.

By default, scans ``results/att_calibration`` for the current hazard_off / 
hazard_on sweep (att_mean 0.56–0.65) and expects run IDs 0–99. Override the
expected grid and results root with command-line options as needed.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


_HPC_DIR = Path(__file__).resolve().parent
_WORKSPACE_DIR = _HPC_DIR.parent
_MODEL_RE = re.compile(r"^Results_model_run_(\d+)\.csv$")
_CONSUMER_RE = re.compile(r"^Results_agents_consumers_run_(\d+)\.csv$")
_DEFAULT_CONDITIONS = ("hazard_off", "hazard_on")
_DEFAULT_ATT_MEANS = tuple(round(value / 100, 2) for value in range(56, 66))


def _parse_csv_list(value: str) -> tuple[str, ...]:
    items = tuple(item.strip() for item in value.split(",") if item.strip())
    if not items:
        raise argparse.ArgumentTypeError("provide at least one comma-separated value")
    return items


def _missing_ranges(run_ids: list[int]) -> str:
    if not run_ids:
        return "none"

    ranges: list[str] = []
    start = previous = run_ids[0]
    for run_id in run_ids[1:]:
        if run_id == previous + 1:
            previous = run_id
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = run_id
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(ranges)


def _index_files(directory: Path, pattern: re.Pattern[str]) -> dict[int, Path]:
    indexed: dict[int, Path] = {}
    for path in directory.iterdir():
        match = pattern.match(path.name)
        if match and path.is_file():
            indexed[int(match.group(1))] = path
    return indexed


def _check_output_dir(directory: Path, expected_runs: int) -> tuple[int, list[int], int]:
    model_files = _index_files(directory, _MODEL_RE)
    consumer_files = _index_files(directory, _CONSUMER_RE)
    complete = 0
    incomplete: list[int] = []

    for run_id in range(expected_runs):
        model_file = model_files.get(run_id)
        consumer_file = consumer_files.get(run_id)
        pair_is_complete = (
            model_file is not None
            and consumer_file is not None
            and model_file.stat().st_size > 0
            and consumer_file.stat().st_size > 0
        )
        if pair_is_complete:
            complete += 1
        else:
            incomplete.append(run_id)

    observed_ids = set(model_files) | set(consumer_files)
    extras = len(observed_ids - set(range(expected_runs)))
    return complete, incomplete, extras


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check model/consumer result-file completion for the calibration sweep."
    )
    parser.add_argument(
        "--results-base",
        type=Path,
        default=_WORKSPACE_DIR / "results" / "att_calibration",
        help="Calibration results root (default: results/att_calibration).",
    )
    parser.add_argument(
        "--expected-runs",
        type=int,
        default=100,
        help="Expected run IDs are 0 through N-1 (default: 100).",
    )
    parser.add_argument(
        "--conditions",
        type=_parse_csv_list,
        default=_DEFAULT_CONDITIONS,
        metavar="LIST",
        help="Comma-separated condition names (default: hazard_off,hazard_on).",
    )
    parser.add_argument(
        "--att-means",
        type=_parse_csv_list,
        default=tuple(f"{value:.2f}" for value in _DEFAULT_ATT_MEANS),
        metavar="LIST",
        help="Comma-separated attitude means (default: 0.56 through 0.65).",
    )
    args = parser.parse_args()

    if args.expected_runs <= 0:
        parser.error("--expected-runs must be greater than zero")

    results_base = args.results_base.resolve()
    if not results_base.is_dir():
        print(f"Results directory not found: {results_base}", file=sys.stderr)
        return 2

    total_scenarios = 0
    total_complete = 0
    all_complete = True
    print(f"Scanning {results_base}")
    print(f"Expected run IDs: 0-{args.expected_runs - 1}\n")

    for condition in args.conditions:
        for att_mean in args.att_means:
            scenario_root = results_base / condition / f"att_mean_{float(att_mean):.2f}"
            output_dirs = sorted(
                {
                    path.parent
                    for pattern in ("Results_model_run_*.csv", "Results_agents_consumers_run_*.csv")
                    for path in scenario_root.rglob(pattern)
                }
            ) if scenario_root.is_dir() else []

            if not output_dirs:
                total_scenarios += 1
                all_complete = False
                print(f"MISSING  {condition:10s} att_mean={float(att_mean):.2f}: no result files")
                continue

            for output_dir in output_dirs:
                total_scenarios += 1
                complete, incomplete, extras = _check_output_dir(
                    output_dir,
                    args.expected_runs,
                )
                total_complete += complete
                status = "COMPLETE" if not incomplete else "INCOMPLETE"
                if incomplete:
                    all_complete = False
                rel_dir = output_dir.relative_to(results_base)
                details = f"missing/incomplete IDs: {_missing_ranges(incomplete)}"
                if extras:
                    details += f"; out-of-range files: {extras}"
                print(
                    f"{status:10s} {str(rel_dir):65s} "
                    f"{complete:3d}/{args.expected_runs} paired  {details}"
                )

    expected_total = total_scenarios * args.expected_runs
    print(
        f"\nSummary: {total_complete}/{expected_total} expected run pairs complete "
        f"across {total_scenarios} scenario output directories."
    )
    return 0 if all_complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
