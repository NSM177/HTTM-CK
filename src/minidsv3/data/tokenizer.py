"""ByteLevel BPE tokenizer training, loading, SHA256 hashing, and roundtrip check."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS: list[str] = ["<eos>", "<pad>", "<unk>"]
EOS_TOKEN = "<eos>"
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train_bpe_tokenizer(
    train_texts: Iterable[str],
    save_path: str | Path,
    *,
    vocab_size: int = 8192,
    min_frequency: int = 2,
) -> tuple[Tokenizer, str]:
    """Train a ByteLevel BPE tokenizer exclusively on training texts."""
    tokenizer = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
    )
    tokenizer.train_from_iterator(train_texts, trainer=trainer)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(save_path))

    sha = file_sha256(save_path)
    sha_path = save_path.with_suffix(save_path.suffix + ".sha256")
    sha_path.write_text(f"{sha}  {save_path.name}\n", encoding="utf-8")
    return tokenizer, sha


def load_tokenizer(path: str | Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))


def verify_roundtrip(tokenizer: Tokenizer, samples: list[str]) -> tuple[int, int]:
    """Return (exact_matches, total_checked)."""
    matches = 0
    for text in samples:
        ids = tokenizer.encode(text).ids
        decoded = tokenizer.decode(ids, skip_special_tokens=True)
        if decoded == text:
            matches += 1
    return matches, len(samples)
