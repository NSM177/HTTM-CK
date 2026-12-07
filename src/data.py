import torch
from datasets import load_dataset
from transformers import AutoTokenizer

def load_wikitext(tokenizer_name="gpt2", max_train_examples=12000, max_valid_examples=2000):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    ds = load_dataset("wikitext", "wikitext-2-raw-v1")
    train_text = "\n\n".join(x for x in ds["train"]["text"][:max_train_examples] if x.strip())
    valid_text = "\n\n".join(x for x in ds["validation"]["text"][:max_valid_examples] if x.strip())
    train_ids = tokenizer(train_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    valid_ids = tokenizer(valid_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    return tokenizer, train_ids, valid_ids

class TokenBlockDataset(torch.utils.data.Dataset):
    def __init__(self, token_ids, seq_len):
        self.ids = token_ids
        self.seq_len = seq_len
    def __len__(self):
        return max(0, (len(self.ids) - 1) // self.seq_len)
    def __getitem__(self, idx):
        start = idx * self.seq_len
        chunk = self.ids[start:start + self.seq_len + 1]
        if len(chunk) < self.seq_len + 1:
            chunk = torch.cat([chunk, torch.zeros(self.seq_len + 1 - len(chunk), dtype=chunk.dtype)])
        return chunk[:-1].long(), chunk[1:].long()
