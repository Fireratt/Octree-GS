"""Summarize one phase and LOD from an Octree-GS profiling.jsonl file."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from utils.profiling import STAGES


def summarize(rows):
    """Report latency when a stage runs and its share across all selected views."""
    span = sum(row["cuda_span_ms"] for row in rows)
    for name in ("wall", "cuda_span", *STAGES, "other"):
        key = name + "_ms"
        values = [row[key] for row in rows if key in row]
        if values:
            p50, p95 = np.percentile(values, [50, 95])
            share = 100 * sum(values) / span if span and name not in ("wall", "cuda_span") else None
            yield name, len(values), np.mean(values), p50, p95, share


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--phase", default="train")
    parser.add_argument("--level", type=int, help="Select only this explicit LOD")
    parser.add_argument("--warmup", type=int, default=0, help="Skip this many matching records")
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    with args.path.open(encoding="utf-8") as log:
        rows = [r for r in map(json.loads, log) if r["phase"] == args.phase
                and r.get("level") == args.level and "cuda_span_ms" in r]
    rows = rows[args.warmup:]
    if not rows:
        parser.error("No matching stage profiles after warmup")

    groups = defaultdict(list)
    if args.phase == "train":
        for row in rows:
            special = [s for s in ("densification", "stats_cleanup", "validation", "save", "checkpoint")
                       if s + "_ms" in row]
            groups["+".join(special) or "ordinary"].append(row)

    print(f"Phase {args.phase}, level {args.level}, warmup {args.warmup}")
    for label, records in [("all", rows), *(groups.items() if len(groups) > 1 else [])]:
        print(f"\n{label} ({len(records)} records)")
        print(f"{'Stage':<20} {'Calls':>7} {'Mean ms':>10} {'P50 ms':>10} {'P95 ms':>10} {'% span':>8}")
        for name, count, mean, p50, p95, share in summarize(records):
            percent = "-" if share is None else f"{share:.2f}"
            print(f"{name:<20} {count:7} {mean:10.3f} {p50:10.3f} {p95:10.3f} {percent:>8}")


if __name__ == "__main__":
    main()
