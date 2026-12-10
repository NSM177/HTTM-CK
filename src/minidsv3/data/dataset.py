"""Packed memmap dataset, padded story dataset, and deterministic resumable loader."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler


def pack_stories_to_bin(
    texts: Iterable[str],
    tokenizer,
    out_path: str | Path,
    *,
    eos_token: str = "<eos>",
) -> tuple[int, str]:
    """Tokenize stories, join with <eos>, write uint16 binary file, return (n_tokens, sha256)."""
    eos_id = tokenizer.token_to_id(eos_token)
    if eos_id is None:
        raise ValueError(f"EOS token {eos_token!r} not found in tokenizer vocabulary")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    token_ids: list[int] = []
    for text in texts:
        ids = tokenizer.encode(text).ids
        token_ids.extend(ids)
        token_ids.append(eos_id)

    arr = np.asarray(token_ids, dtype=np.uint16)
    arr.tofile(out_path)

    sha = hashlib.sha256(arr.tobytes()).hexdigest()
    return int(arr.size), sha


def create_synthetic_bin(
    out_path: str | Path,
    num_tokens: int,
    vocab_size: int,
    seed: int = 42,
) -> tuple[int, str]:
    """Create a deterministic synthetic uint16 token binary file for smoke tests/unit tests."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, vocab_size, size=num_tokens, dtype=np.uint16)
    arr.tofile(out_path)
    sha = hashlib.sha256(arr.tobytes()).hexdigest()
    return int(arr.size), sha


class PackedDataset(Dataset):
    """Memory-mapped uint16 dataset slicing chunks of length `seq_len + 1 + max_mtp_depth`."""

    def __init__(
        self,
        bin_path: str | Path,
        seq_len: int,
        max_mtp_depth: int = 2,
    ) -> None:
        self.bin_path = Path(bin_path)
        self.seq_len = int(seq_len)
        self.max_mtp_depth = int(max_mtp_depth)
        self.chunk_len = self.seq_len + 1 + self.max_mtp_depth

        self._data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        self.num_tokens = int(self._data.size)
        # Non-overlapping stride of seq_len ensures each chunk fits strictly within file bounds
        if self.num_tokens < self.chunk_len:
            raise ValueError(
                f"Binary file {self.bin_path} has {self.num_tokens} tokens, "
                f"smaller than chunk_len={self.chunk_len}"
            )
        self.num_chunks = (self.num_tokens - self.chunk_len) // self.seq_len + 1

    def __len__(self) -> int:
        return self.num_chunks

    def __getitem__(self, idx: int) -> torch.Tensor:
        if idx < 0 or idx >= self.num_chunks:
            raise IndexError(f"Chunk index {idx} out of range [0, {self.num_chunks})")
        start = idx * self.seq_len
        end = start + self.chunk_len
        chunk = np.array(self._data[start:end], dtype=np.int64)
        return torch.from_numpy(chunk)


class ResumableSampler(Sampler[int]):
    """Deterministic epoch-seeded sampler that can resume from an exact sample cursor."""

    def __init__(
        self,
        num_samples: int,
        *,
        seed: int = 42,
        shuffle: bool = True,
        start_cursor: int = 0,
    ) -> None:
        self.num_samples = num_samples
        self.seed = seed
        self.shuffle = shuffle
        self.cursor = int(start_cursor)

    def _epoch_order(self, epoch: int) -> np.ndarray:
        if not self.shuffle:
            return np.arange(self.num_samples, dtype=np.int64)
        rng = np.random.default_rng(self.seed + epoch * 1000003)
        return rng.permutation(self.num_samples)

    def __iter__(self):
        epoch = self.cursor // self.num_samples
        offset = self.cursor % self.num_samples
        order = self._epoch_order(epoch)
        for idx in order[offset:]:
            yield int(idx)

    def __len__(self) -> int:
        offset = self.cursor % self.num_samples
        return self.num_samples - offset


class PaddedStoryDataset(Dataset):
    """Per-story padded/truncated dataset with attention_mask and -100 padded labels."""

    def __init__(
        self,
        stories: list[str],
        tokenizer,
        max_len: int,
        *,
        pad_token: str = "<pad>",
        eos_token: str = "<eos>",
    ) -> None:
        self.stories = stories
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.pad_id = tokenizer.token_to_id(pad_token)
        self.eos_id = tokenizer.token_to_id(eos_token)
        if self.pad_id is None or self.eos_id is None:
            raise ValueError("Tokenizer must define <pad> and <eos> tokens")

    def __len__(self) -> int:
        return len(self.stories)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ids = self.tokenizer.encode(self.stories[idx]).ids + [self.eos_id]
        ids = ids[: self.max_len + 1]
        seq_len = len(ids)

        pad_needed = (self.max_len + 1) - seq_len
        padded = ids + [self.pad_id] * pad_needed
        input_ids = torch.tensor(padded[:-1], dtype=torch.long)
        labels = torch.tensor(padded[1:], dtype=torch.long)
        attention_mask = torch.tensor(
            [1] * min(seq_len - 1, self.max_len) + [0] * max(0, self.max_len - (seq_len - 1)),
            dtype=torch.long,
        )
        labels = labels.masked_fill(attention_mask == 0, -100)
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }


def make_loader(
    dataset: PackedDataset,
    batch_size: int,
    *,
    seed: int = 42,
    shuffle: bool = True,
    num_workers: int = 0,
    start_cursor: int = 0,
    drop_last: bool = True,
) -> DataLoader:
    sampler = ResumableSampler(
        num_samples=len(dataset),
        seed=seed,
        shuffle=shuffle,
        start_cursor=start_cursor,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=torch.cuda.is_available(),
    )
