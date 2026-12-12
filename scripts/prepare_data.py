"""Prepare TinyStories splits, train BPE 8k tokenizer, and pack uint16 binaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from minidsv3.data.dataset import pack_stories_to_bin
from minidsv3.data.prepare_tinystories import (
    deduplicate_stories,
    load_tinystories_csv,
    load_tinystories_hf,
    save_data_report,
    save_split_ids,
    split_stories,
    summarize_splits,
)
from minidsv3.data.tokenizer import train_bpe_tokenizer, verify_roundtrip


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare TinyStories dataset for Mini DeepSeek-V3")
    p.add_argument("--dataset", default="roneneldan/TinyStories",
                   help="HF dataset name (used only when --train-csv/--val-csv are not given)")
    p.add_argument("--train-csv", default=None, help="Local CSV with training stories (e.g. Kaggle input)")
    p.add_argument("--val-csv", default=None, help="Local CSV with official validation stories (used as test)")
    p.add_argument("--text-column", default=None, help="CSV column holding the story text (auto-detect if omitted)")
    p.add_argument("--output-dir", default="data_cache/tinystories")
    p.add_argument("--splits-dir", default="splits")
    p.add_argument("--tokenizer-out", default="artifacts/tokenizer.json")
    p.add_argument("--vocab-size", type=int, default=8192)
    p.add_argument("--val-size", type=int, default=10000)
    p.add_argument("--max-train-stories", type=int, default=300000)
    p.add_argument("--min-chars", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if bool(args.train_csv) != bool(args.val_csv):
        raise SystemExit("--train-csv and --val-csv must be given together")
    if args.train_csv:
        print(f"Loading CSV: train={args.train_csv} | validation={args.val_csv}")
        raw_train, raw_val, source_info = load_tinystories_csv(
            args.train_csv, args.val_csv, text_column=args.text_column
        )
        print(json.dumps(source_info, indent=2, ensure_ascii=False))
    else:
        print(f"Loading dataset: {args.dataset}")
        raw_train, raw_val = load_tinystories_hf(args.dataset)
        source_info = {"source": "huggingface", "dataset": args.dataset}

    print("Deduplicating official validation (test) split...")
    test_dedup, test_stats = deduplicate_stories(raw_val, min_chars=args.min_chars)
    test_hashes = {h for h, _ in test_dedup}

    print("Deduplicating train split (excluding test hashes)...")
    train_dedup, train_stats = deduplicate_stories(
        raw_train,
        min_chars=args.min_chars,
        exclude_hashes=test_hashes,
    )

    splits = split_stories(
        train_pool=train_dedup,
        official_val=test_dedup,
        val_size=args.val_size,
        max_train_stories=args.max_train_stories,
        seed=args.seed,
    )
    split_id_hashes = save_split_ids(splits, args.splits_dir)
    split_summary = summarize_splits(splits)

    print(f"Training BPE tokenizer (vocab={args.vocab_size}) on train split only...")
    train_texts = [t for _, t in splits["train"]]
    tokenizer, tok_sha = train_bpe_tokenizer(
        train_texts,
        save_path=args.tokenizer_out,
        vocab_size=args.vocab_size,
    )
    matched, checked = verify_roundtrip(tokenizer, train_texts[:1000])
    print(f"Tokenizer SHA256: {tok_sha} | Roundtrip: {matched}/{checked}")

    bin_meta: dict[str, dict[str, object]] = {}
    for split_name in ("train", "val", "test"):
        texts = [t for _, t in splits[split_name]]
        n_tokens, bin_sha = pack_stories_to_bin(texts, tokenizer, out_dir / f"{split_name}.bin")
        bin_meta[split_name] = {"num_tokens": n_tokens, "sha256": bin_sha}
        print(f"Packed {split_name}.bin: {n_tokens:,} tokens | sha256={bin_sha[:12]}...")

    meta = {
        "dataset": "csv" if args.train_csv else args.dataset,
        "source": source_info,
        "seed": args.seed,
        "vocab_size": tokenizer.get_vocab_size(),
        "tokenizer_path": str(args.tokenizer_out),
        "tokenizer_sha256": tok_sha,
        "roundtrip_exact": f"{matched}/{checked}",
        "dedup_stats": {"train": train_stats, "test": test_stats},
        "split_summary": split_summary,
        "split_id_hashes": split_id_hashes,
        "binaries": bin_meta,
    }
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    save_data_report(meta, Path("docs/data_report.json"))
    print(f"Saved metadata to {meta_path}")


if __name__ == "__main__":
    main()
