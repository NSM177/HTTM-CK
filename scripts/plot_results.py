"""Generate publication-ready figures directly from metrics.jsonl logs (PLAN.md M3-8)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot experiment curves and heatmaps from metrics.jsonl")
    p.add_argument("--runs-dir", default="results/runs")
    p.add_argument("--out-dir", default="results/figures")
    return p.parse_args()


def load_metrics(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main() -> None:
    args = parse_args()
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_logs: dict[str, list[dict]] = {}
    for mf in sorted(runs_dir.glob("**/metrics.jsonl")):
        run_logs[mf.parent.name] = load_metrics(mf)

    if not run_logs:
        print(f"No metrics.jsonl found under {runs_dir}")
        return

    # 1. Val loss vs tokens_seen
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, recs in run_logs.items():
        pts = [(r["tokens_seen"], r["val_loss"]) for r in recs if "val_loss" in r]
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, marker="o", label=name)
    ax.set_xlabel("Tokens seen")
    ax.set_ylabel("Validation Loss (NTP head)")
    ax.set_title("Validation Loss vs Tokens")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "val_loss_vs_tokens.png", dpi=150)
    plt.close(fig)

    # 2. Val loss vs wallclock time
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, recs in run_logs.items():
        pts = [(r["wallclock_s"] / 60.0, r["val_loss"]) for r in recs if "val_loss" in r]
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, marker="o", label=name)
    ax.set_xlabel("Wall-clock time (minutes)")
    ax.set_ylabel("Validation Loss (NTP head)")
    ax.set_title("Validation Loss vs Wall-Clock Time")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "B_val_loss_vs_wallclock.png", dpi=150)
    plt.close(fig)

    # 3. Mean MaxVio_batch over steps
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, recs in run_logs.items():
        pts = [
            (r["step"], float(np.mean(r["maxvio_batch"])))
            for r in recs
            if r.get("maxvio_batch")
        ]
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, label=name)
    ax.set_xlabel("Step")
    ax.set_ylabel("Mean MaxVio (batch)")
    ax.set_title("Expert Load Imbalance (MaxVio) over Training")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "A_maxvio_over_steps.png", dpi=150)
    plt.close(fig)

    # 4. Final load fraction heatmap per run
    for name, recs in run_logs.items():
        last_with_load = next((r for r in reversed(recs) if r.get("load_fraction")), None)
        if not last_with_load:
            continue
        mat = np.array(last_with_load["load_fraction"], dtype=float)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        im = ax.imshow(mat, aspect="auto", cmap="viridis")
        ax.set_xlabel("Routed Expert")
        ax.set_ylabel("MoE Layer")
        ax.set_title(f"Expert Load Fraction ({name})")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(out_dir / f"A_load_heatmap_{name}.png", dpi=150)
        plt.close(fig)

    print(f"Saved figures to {out_dir}")


if __name__ == "__main__":
    main()
