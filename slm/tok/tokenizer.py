"""Our own byte-level BPE tokenizer.

Design choices (see REPORT.md, Part 1):
* byte-level BPE -> no unknown tokens, any script (Devanagari, ₹, emoji) works;
* digits are split one per token (as in Llama) -> "₹40,000" is "₹" "4" "0" "," "0" "0" "0":
  every number is spelled the same way everywhere, which makes copying prices
  from a record exact and lets the JSON grammar treat a number as "digit tokens";
* "₹" is a single token (it is frequent in our data, and we also force it);
* special tokens are only ever inserted by code as ids. Text from customers or
  package records goes through ``encode_text`` which defuses "<|" so record text
  can never turn into a control token (Job B rule: package text is data).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator

SPECIALS = [
    "<|pad|>", "<|bos|>", "<|eos|>", "<|sys|>", "<|user|>", "<|asst|>",
    "<|rec|>", "<|/rec|>", "<|hist|>", "<|end|>",
]
FORCED = ["₹", " ₹", "INR", " lakh", " wala", " nights", " days"]


def train_tokenizer(texts: Iterable[str], vocab_size: int, out_path: str | Path) -> None:
    from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(r"\p{N}"), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_path))


class Tok:
    def __init__(self, path: str | Path):
        from tokenizers import Tokenizer

        self.path = str(path)
        self.tk = Tokenizer.from_file(self.path)
        self.sp = {s: self.tk.token_to_id(s) for s in SPECIALS}
        assert all(v is not None for v in self.sp.values()), "tokenizer is missing special tokens"
        self.special_ids = set(self.sp.values())
        self.vocab_size = self.tk.get_vocab_size()
        self.pad, self.bos, self.eos = self.sp["<|pad|>"], self.sp["<|bos|>"], self.sp["<|eos|>"]
        self.end = self.sp["<|end|>"]
        self._strs: list[str] | None = None

    @staticmethod
    def sanitize(text: str) -> str:
        # control tokens all start with "<|"; break that pair in untrusted text
        return text.replace("<|", "< |")

    def encode_text(self, text: str) -> list[int]:
        ids = self.tk.encode(self.sanitize(text), add_special_tokens=False).ids
        assert not (set(ids) & self.special_ids), "untrusted text produced a control token"
        return ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self.tk.encode_batch([self.sanitize(t) for t in texts], add_special_tokens=False)]

    def decode(self, ids: Iterable[int]) -> str:
        return self.tk.decode([i for i in ids if i not in self.special_ids], skip_special_tokens=True)

    def token_strings(self) -> list[str]:
        """Decoded text of every token id (used by the JSON grammar)."""
        if self._strs is None:
            self._strs = [
                "" if i in self.special_ids else self.tk.decode([i], skip_special_tokens=True)
                for i in range(self.vocab_size)
            ]
        return self._strs

    def id(self, special: str) -> int:
        return self.sp[special]


def iter_jsonl_text(paths: list[str], field: str = "text", limit_chars: int | None = None) -> Iterator[str]:
    n = 0
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                t = json.loads(line)[field]
                n += len(t)
                yield t
                if limit_chars and n >= limit_chars:
                    return
