"""Training data streams.

Pretraining: one flat uint16 token file (``train.bin``), cut into windows of
seq_len+1 tokens. The order is a seeded permutation per epoch and sample
number g goes to (step, micro-step, rank) deterministically, so resuming from
step s replays exactly the batches a non-stopped run would have seen.

SFT: chat-formatted examples; the loss is only on the assistant's tokens.
"""
from __future__ import annotations

import json
import random

import numpy as np
import torch

from ..chat import job_a_prompt, job_b_prompt, system_ids
from ..infer.grammar import JobADecoder


class TokenWindows:
    def __init__(self, path: str, seq_len: int, seed: int = 1234):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq = seq_len
        self.n = (len(self.data) - 1) // seq_len
        assert self.n > 0, f"{path} is smaller than one window"
        self.seed = seed
        self._perm_epoch = -1
        self._perm = None

    def _perm_for(self, epoch: int) -> np.ndarray:
        if epoch != self._perm_epoch:
            self._perm = np.random.default_rng(self.seed + epoch).permutation(self.n)
            self._perm_epoch = epoch
        return self._perm

    def window(self, g: int) -> np.ndarray:
        epoch, i = divmod(g, self.n)
        w = int(self._perm_for(epoch)[i])
        return np.asarray(self.data[w * self.seq: w * self.seq + self.seq + 1], dtype=np.int64)

    def batch(self, step: int, micro: int, n_micro: int, rank: int, world: int, mb: int):
        base = ((step * n_micro + micro) * world + rank) * mb
        arr = np.stack([self.window(base + i) for i in range(mb)])
        t = torch.from_numpy(arr)
        return t[:, :-1], t[:, 1:]

    def eval_batches(self, n_windows: int, mb: int, rank: int, world: int):
        """Fixed held-out windows (in file order), split across ranks."""
        idx = list(range(min(n_windows, self.n)))[rank::world]
        for i in range(0, len(idx), mb):
            arr = np.stack([np.asarray(self.data[w * self.seq: w * self.seq + self.seq + 1], dtype=np.int64)
                            for w in idx[i:i + mb]])
            t = torch.from_numpy(arr)
            yield t[:, :-1], t[:, 1:]


# ----------------------------------------------------------------------------- SFT
def sft_example_ids(tok, dec: JobADecoder, ex: dict) -> tuple[list[int], list[int]]:
    """(input ids, labels) for one single-turn example; labels -100 outside the answer."""
    if ex["job"] == "A":
        prompt = job_a_prompt(tok, ex.get("history", []), ex["message"])
        target = dec.encode_target(ex["gold"]) + [tok.end]
    else:
        prompt = job_b_prompt(tok, ex["question"], ex["records"])
        target = tok.encode_text(ex["gold_answer"]) + [tok.end]
    ids = prompt + target
    labels = [-100] * len(prompt) + target
    return ids, labels


def multi_turn_ids(tok, dec: JobADecoder, exs: list[dict]) -> tuple[list[int], list[int]]:
    """Append-only multi-turn chat (what the engine serves): later turns follow earlier answers."""
    sys_ids = system_ids(tok)
    ids, labels = list(sys_ids), [-100] * len(sys_ids)
    for ex in exs:
        one, lab = sft_example_ids(tok, dec, ex)
        one, lab = one[len(sys_ids):], lab[len(sys_ids):]
        ids += one
        labels += lab
    return ids, labels


class SFTData:
    def __init__(self, path: str, tok, max_len: int, seed: int = 0, multi_turn_frac: float = 0.15):
        dec = JobADecoder(tok)
        rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        rng = random.Random(seed)
        self.items: list[tuple[list[int], list[int]]] = []
        dropped = 0
        for ex in rows:
            ids, lab = sft_example_ids(tok, dec, ex)
            if len(ids) <= max_len + 1:
                self.items.append((ids, lab))
            else:
                dropped += 1
        n_multi = int(len(rows) * multi_turn_frac)
        for _ in range(n_multi):
            group = rng.sample(rows, rng.randint(2, 3))
            ids, lab = multi_turn_ids(tok, dec, group)
            if len(ids) <= max_len + 1:
                self.items.append((ids, lab))
        self.dropped = dropped
        self.pad = tok.pad
        self.seed = seed

    def __len__(self):
        return len(self.items)

    def _order(self, epoch: int, group: int) -> np.ndarray:
        """Example order for one epoch: shuffled, then sorted by length inside chunks of 2048, so that the
        `group` examples of one micro-step (all ranks) have similar lengths (little padding, balanced ranks).
        The micro-step groups are shuffled again inside each chunk, so short and long ones are mixed in time.
        A pure function of (seed, epoch, group): resuming gives the same order."""
        key = (epoch, group)
        if getattr(self, "_order_key", None) != key:
            rng = np.random.default_rng(self.seed + epoch)
            perm = rng.permutation(len(self.items))
            lens = np.array([len(self.items[k][0]) for k in perm])
            out = []
            for s0 in range(0, len(perm), 2048):
                c = perm[s0:s0 + 2048][np.argsort(lens[s0:s0 + 2048], kind="stable")]
                blocks = [c[i:i + group] for i in range(0, len(c), group)]
                for bi in rng.permutation(len(blocks)):
                    out.extend(blocks[bi])
            self._order_arr, self._order_key = np.array(out), key
        return self._order_arr

    def batch(self, step: int, micro: int, n_micro: int, rank: int, world: int, mb: int):
        base = ((step * n_micro + micro) * world + rank) * mb
        rows = []
        for i in range(mb):
            g = base + i
            epoch, j = divmod(g, len(self.items))
            order = self._order(epoch, mb * world)
            rows.append(self.items[int(order[j])])
        L = max(len(r[0]) for r in rows) - 1
        x = torch.full((mb, L), self.pad, dtype=torch.long)
        y = torch.full((mb, L), -100, dtype=torch.long)
        for i, (ids, lab) in enumerate(rows):
            n = len(ids) - 1
            x[i, :n] = torch.tensor(ids[:-1])
            y[i, :n] = torch.tensor(lab[1:])
        return x, y
