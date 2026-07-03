"""Render the curriculum's headline artifact: the tokens/sec progression chart.

Reads results/progression.csv and draws a bar chart of decode throughput per
technique, in curriculum order, so the "it got faster, step by step" story is
visible at a glance. Optionally overlays TTFT and peak memory.

    uv run python -m bench.plot                     # -> results/progression.png
    uv run python -m bench.plot --metric total_tok_s
    uv run python -m bench.plot --device cuda       # filter to one device

This is intentionally dependency-light (pandas + matplotlib). If a module logged
multiple rows for the same label (e.g. repeated runs), we take the best (max
throughput) so the chart shows each technique's achieved ceiling.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless / WSL-safe
import matplotlib.pyplot as plt
import pandas as pd

from .harness import RESULTS_CSV


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot the inference-speed progression.")
    ap.add_argument("--csv", type=Path, default=RESULTS_CSV)
    ap.add_argument("--metric", default="throughput_tok_s",
                    help="column to plot (throughput_tok_s | total_tok_s | ttft_ms)")
    ap.add_argument("--device", default=None, help="filter to a device substring, e.g. cuda")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if not args.csv.exists():
        raise SystemExit(
            f"No results yet at {args.csv}. Run a module benchmark first "
            f"(try: python -m bench.harness for a self-test row)."
        )

    df = pd.read_csv(args.csv)
    if args.device:
        df = df[df["device"].str.contains(args.device, case=False, na=False)]
    if df.empty:
        raise SystemExit("No rows match the filter.")

    # Order by module id (00,01,02,...) then keep the best run per (module,label).
    df["order"] = df["module"].str.extract(r"^(\d+)").fillna("99").astype(int)
    higher_is_better = args.metric != "ttft_ms"
    agg = "max" if higher_is_better else "min"
    grouped = (
        df.sort_values("order")
        .groupby(["order", "module", "label"], as_index=False)[args.metric]
        .agg(agg)
        .sort_values("order")
    )

    labels = [f"{m}\n{l}" for m, l in zip(grouped["module"], grouped["label"])]
    values = grouped[args.metric].tolist()

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.1), 5))
    bars = ax.bar(range(len(values)), values, color="#4C72B0")
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(args.metric)
    ax.set_title(f"LLM inference progression — {args.metric}"
                 + (f" ({args.device})" if args.device else ""))
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}",
                ha="center", va="bottom", fontsize=8)
    fig.tight_layout()

    out = args.out or args.csv.parent / f"progression_{args.metric}.png"
    fig.savefig(out, dpi=130)
    print(f"Wrote {out}  ({len(values)} techniques plotted)")


if __name__ == "__main__":
    main()
