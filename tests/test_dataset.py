"""Unit tests for PackedDataset, ResumableSampler, PaddedStoryDataset, and leak-free splits."""

from __future__ import annotations

from pathlib import Path

import torch

from minidsv3.data.dataset import (
    PackedDataset,
    PaddedStoryDataset,
    create_synthetic_bin,
    make_loader,
)
import pytest

from minidsv3.data.prepare_tinystories import (
    deduplicate_stories,
    load_tinystories_csv,
    split_stories,
)
from minidsv3.data.tokenizer import train_bpe_tokenizer, verify_roundtrip


def test_packed_dataset_bounds_determinism_and_resume(tmp_path: Path) -> None:
    bin_path = tmp_path / "tokens.bin"
    create_synthetic_bin(bin_path, num_tokens=500, vocab_size=128, seed=7)

    ds = PackedDataset(bin_path, seq_len=16, max_mtp_depth=2)
    assert len(ds) > 0
    for idx in range(len(ds)):
        chunk = ds[idx]
        assert chunk.shape == (19,)  # 16 + 1 + 2

    # Same seed -> identical batches
    l1 = list(make_loader(ds, batch_size=4, seed=42, shuffle=True, drop_last=True))
    l2 = list(make_loader(ds, batch_size=4, seed=42, shuffle=True, drop_last=True))
    assert len(l1) == len(l2) and len(l1) >= 3
    for b1, b2 in zip(l1, l2):
        torch.testing.assert_close(b1, b2)

    # Resume from cursor = 8 (after 2 batches of size 4) matches batch index 2 onwards
    l_resumed = list(
        make_loader(ds, batch_size=4, seed=42, shuffle=True, start_cursor=8, drop_last=True)
    )
    torch.testing.assert_close(l_resumed[0], l1[2])


def test_dedup_split_zero_leakage_and_tokenizer_padded_dataset(tmp_path: Path) -> None:
    raw_train = [f"Once upon a time story number {i} lived happily." for i in range(40)]
    raw_train.append(raw_train[0])  # exact duplicate
    raw_val = [
        "Once upon a time story number 0 lived happily.",  # overlap with train!
        "A brand new validation story about a little fox.",
        "Another unique validation story about a friendly bear.",
    ]

    val_dedup, _ = deduplicate_stories(raw_val)
    test_hashes = {h for h, _ in val_dedup}
    train_dedup, _ = deduplicate_stories(raw_train, exclude_hashes=test_hashes)

    splits = split_stories(train_dedup, val_dedup, val_size=5, max_train_stories=30, seed=42)
    h_train = {h for h, _ in splits["train"]}
    h_val = {h for h, _ in splits["val"]}
    h_test = {h for h, _ in splits["test"]}
    assert not (h_train & h_val)
    assert not (h_train & h_test)
    assert not (h_val & h_test)

    train_texts = [t for _, t in splits["train"]]
    tok, sha = train_bpe_tokenizer(train_texts, tmp_path / "tok.json", vocab_size=256)
    assert len(sha) == 64
    matched, total = verify_roundtrip(tok, train_texts[:10])
    assert matched == total

    pds = PaddedStoryDataset(train_texts[:4], tok, max_len=32)
    sample = pds[0]
    assert sample["input_ids"].shape == (32,)
    assert sample["labels"].shape == (32,)
    assert sample["attention_mask"].shape == (32,)
    assert (sample["labels"][sample["attention_mask"] == 0] == -100).all()


def test_load_tinystories_csv_detects_column_and_drops_empty(tmp_path: Path) -> None:
    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "validation.csv"
    train_csv.write_bytes('label,text\n0,"Once upon a time, a cat."\n1,\n2,"Line one\nline two."\n'.encode("utf-8"))
    val_csv.write_bytes("label,text\n0,A dog ran.\n".encode("utf-8"))

    train, val, info = load_tinystories_csv(train_csv, val_csv)
    assert train == ["Once upon a time, a cat.", "Line one\nline two."]
    assert val == ["A dog ran."]
    assert info["train"]["text_column"] == "text"
    assert info["train"]["rows"] == 3 and info["train"]["rows_empty_dropped"] == 1

    with pytest.raises(ValueError):
        load_tinystories_csv(train_csv, val_csv, text_column="missing")
