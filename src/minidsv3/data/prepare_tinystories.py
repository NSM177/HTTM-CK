"""TinyStories cleaning, exact-hash deduplication, and leak-free story-level splitting."""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Iterable

_WS_RE = re.compile(r"\s+")


def normalize_story(text: str) -> str:
    return _WS_RE.sub(" ", text.strip())


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def deduplicate_stories(
    stories: Iterable[str],
    *,
    min_chars: int = 20,
    exclude_hashes: set[str] | None = None,
) -> tuple[list[tuple[str, str]], dict[str, int]]:
    """Normalize, filter short stories, and deduplicate by exact SHA256 hash.

    Returns:
        kept: list of (story_hash, normalized_text)
        stats: counts of total, too_short, duplicates, excluded, kept
    """
    seen: set[str] = set()
    excluded = exclude_hashes or set()
    kept: list[tuple[str, str]] = []
    stats = {"total": 0, "too_short": 0, "duplicates": 0, "excluded": 0, "kept": 0}

    for raw in stories:
        stats["total"] += 1
        norm = normalize_story(raw)
        if len(norm) < min_chars:
            stats["too_short"] += 1
            continue
        h = text_hash(norm)
        if h in excluded:
            stats["excluded"] += 1
            continue
        if h in seen:
            stats["duplicates"] += 1
            continue
        seen.add(h)
        kept.append((h, norm))

    stats["kept"] = len(kept)
    return kept, stats


def split_stories(
    train_pool: list[tuple[str, str]],
    official_val: list[tuple[str, str]],
    *,
    val_size: int = 10000,
    max_train_stories: int | None = 300000,
    seed: int = 42,
) -> dict[str, list[tuple[str, str]]]:
    """Create deterministic leak-free train/val/test splits at story level.

    - test: official validation split (already deduped against train).
    - val: seeded random sample from train_pool.
    - train: seeded random sample from remaining train_pool.
    """
    test_hashes = {h for h, _ in official_val}
    clean_pool = [(h, t) for h, t in train_pool if h not in test_hashes]

    rng = random.Random(seed)
    indices = list(range(len(clean_pool)))
    rng.shuffle(indices)

    actual_val_size = min(val_size, max(1, len(indices) // 10))
    val_idx = indices[:actual_val_size]
    rem_idx = indices[actual_val_size:]
    if max_train_stories is not None:
        rem_idx = rem_idx[:max_train_stories]

    train_split = [clean_pool[i] for i in rem_idx]
    val_split = [clean_pool[i] for i in val_idx]
    test_split = list(official_val)

    # Assert zero leakage
    s_train = {h for h, _ in train_split}
    s_val = {h for h, _ in val_split}
    s_test = {h for h, _ in test_split}
    if (s_train & s_val) or (s_train & s_test) or (s_val & s_test):
        raise RuntimeError("Data leakage detected between train/val/test splits!")

    return {"train": train_split, "val": val_split, "test": test_split}


def save_split_ids(splits: dict[str, list[tuple[str, str]]], splits_dir: str | Path) -> dict[str, str]:
    splits_dir = Path(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for name, items in splits.items():
        out_path = splits_dir / f"{name}.ids"
        content = "\n".join(h for h, _ in items) + "\n"
        out_path.write_text(content, encoding="utf-8")
        hashes[name] = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return hashes


def load_tinystories_hf(dataset_name: str = "roneneldan/TinyStories") -> tuple[list[str], list[str]]:
    from datasets import load_dataset

    ds = load_dataset(dataset_name)
    train_texts = [row["text"] for row in ds["train"]]
    val_texts = [row["text"] for row in ds["validation"]]
    return train_texts, val_texts


def summarize_splits(splits: dict[str, list[tuple[str, str]]]) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for name, items in splits.items():
        lengths = [len(t) for _, t in items]
        report[name] = {
            "num_stories": len(items),
            "avg_chars": round(sum(lengths) / max(1, len(lengths)), 2),
            "min_chars": min(lengths) if lengths else 0,
            "max_chars": max(lengths) if lengths else 0,
        }
    return report


def save_data_report(report: dict[str, Any], out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
