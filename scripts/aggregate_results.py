"""Aggregate summary.json files across runs into results/summary.csv (mean ± std across seeds)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Aggregate run summaries into CSV")
    p.add_argument("--runs-dir", default="results/runs")
    p.add_argument("--out", default="results/summary.csv")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    runs_dir = Path(args.runs_dir)
    rows: list[dict[str, object]] = []

    for summary_file in sorted(runs_dir.glob("**/summary.json")):
        data = json.loads(summary_file.read_text(encoding="utf-8"))
        row = {
            "run_dir": summary_file.parent.name,
            "exp_id": data.get("exp_id"),
            "seed": data.get("seed"),
            "total_steps": data.get("total_steps"),
            "total_tokens": data.get("total_tokens"),
            "wallclock_s": data.get("wallclock_s"),
            "avg_tok_per_s": data.get("avg_tok_per_s"),
            "train_loss_final": data.get("train_loss_final"),
            "val_loss_best": data.get("val_loss_best"),
            "val_ppl_best": data.get("val_ppl_best"),
            "maxvio_batch_mean": data.get("maxvio_batch_mean"),
            "maxvio_batch_last10pct": data.get("maxvio_batch_last10pct"),
            "max_mem_alloc_mb": data.get("max_mem_alloc_mb"),
        }
        test_eval = summary_file.parent / "eval_test.json"
        if test_eval.exists():
            t = json.loads(test_eval.read_text(encoding="utf-8"))
            row["test_loss"] = t.get("val_loss")
            row["test_ppl"] = t.get("ppl")
        rows.append(row)

    if not rows:
        print(f"No summary.json found under {runs_dir}")
        return

    df = pd.DataFrame(rows)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    numeric_cols = [
        c for c in [
            "train_loss_final",
            "val_loss_best",
            "val_ppl_best",
            "test_loss",
            "test_ppl",
            "maxvio_batch_mean",
            "maxvio_batch_last10pct",
            "avg_tok_per_s",
            "max_mem_alloc_mb",
        ]
        if c in df.columns
    ]
    grouped = df.groupby("exp_id")[numeric_cols].agg(["mean", "std", "count"])
    agg_path = out_path.with_name(out_path.stem + "_grouped.csv")
    grouped.to_csv(agg_path)
    print(f"Wrote {len(df)} runs to {out_path} and grouped stats to {agg_path}")


if __name__ == "__main__":
    main()
