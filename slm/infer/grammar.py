"""Job A: a decoder that cannot produce invalid JSON.

The output always has this exact shape (keys fixed, in this order):

  {"deliver": ["list_trips", ...], "places": ["coorg"], "not_places": [], "days": 6,
   "party": {"adults": 4, "children": 0}, "budget_max": null, "tier": null}

The JSON is cut into *segments*: fixed structure text (forced, the model never
chooses it), enum choices (the model picks among valid options only), free
strings (only tokens made of place-name characters, ended by a quote) and
integers (only digit tokens, ended by the next structure segment).
Each segment is tokenized on its own, and the SFT targets are built from the
very same segments (``encode_target``), so training and decoding agree on
tokenization.

The model only ever sees allowed tokens with a non -inf score, so any output
is valid JSON with only the allowed fields - by construction, not by luck.
"""
from __future__ import annotations

import math
import string
from typing import Callable

import torch

DELIVER = ["list_trips", "open_trip", "compare", "cheapest", "price", "book", "question", "complaint", "smalltalk"]
PLACE_CHARS = set(string.ascii_lowercase + string.digits + " -.'&")
MAX_DELIVER, MAX_PLACES, MAX_STR_TOKENS, MAX_DIGITS = 4, 4, 10, 7

Feed = Callable[[list[int]], torch.Tensor]  # feeds tokens, returns next-token logits [V]


class JobADecoder:
    def __init__(self, tok):
        self.tok = tok
        self.enc_cache: dict[str, list[int]] = {}
        strs = tok.token_strings()
        self.content_ids = torch.tensor(
            [i for i, s in enumerate(strs) if s and all(c in PLACE_CHARS for c in s)], dtype=torch.long)
        # a place name never starts with a space
        self.first_ids = torch.tensor(
            [i for i, s in enumerate(strs) if s and s[0] != " " and all(c in PLACE_CHARS for c in s)], dtype=torch.long)
        self.digit_ids = {s: i for i, s in enumerate(strs) if len(s) == 1 and s in "0123456789"}  # not "²" (isdigit)
        assert len(self.digit_ids) == 10, "tokenizer must have one token per digit"
        self.digit_tensor = torch.tensor(sorted(self.digit_ids.values()), dtype=torch.long)

    def enc(self, s: str) -> list[int]:
        if s not in self.enc_cache:
            self.enc_cache[s] = self.tok.encode_text(s)
        return self.enc_cache[s]

    def encode_target(self, gold: dict) -> list[int]:
        ids: list[int] = []
        for s in build_segments(gold):
            ids += self.enc(s)
        return ids

    # ------------------------------------------------------------------ decoding primitives
    def _pick(self, logits: torch.Tensor, allowed: torch.Tensor) -> tuple[int, float]:
        sub = logits.float()[allowed]
        j = int(torch.argmax(sub))
        p = float(torch.softmax(sub, -1)[j])
        return int(allowed[j]), p

    def choose(self, feed: Feed, logits: torch.Tensor, options: list[str]) -> tuple[int, torch.Tensor, float]:
        """Pick one option string, token by token, among valid continuations only."""
        return self.choose_seqs(feed, logits, [self.enc(o) for o in options])

    def choose_seqs(self, feed: Feed, logits: torch.Tensor, seqs: list[list[int]]) -> tuple[int, torch.Tensor, float]:
        """Like ``choose``, for token sequences. No sequence may be a strict prefix of another."""
        options = seqs
        alive = list(range(len(options)))
        depth, conf = 0, 1.0
        while True:
            if len(alive) == 1:
                rest = seqs[alive[0]][depth:]
                if rest:
                    logits = feed(rest)
                return alive[0], logits, conf
            cand = sorted({seqs[i][depth] for i in alive})
            tid, p = self._pick(logits, torch.tensor(cand))
            conf *= p
            alive = [i for i in alive if seqs[i][depth] == tid]
            depth += 1
            if len(alive) > 1 or depth < len(seqs[alive[0]]):
                logits = feed([tid])
            else:
                logits = feed([tid])
                return alive[0], logits, conf

    def free_string(self, feed: Feed, logits: torch.Tensor) -> tuple[str, torch.Tensor, float]:
        """Place name: only place-name-character tokens, ended by a quote token."""
        quote = self.enc('"')
        out: list[int] = []
        conf = 1.0
        for _ in range(MAX_STR_TOKENS):
            allowed = self.first_ids if not out else torch.cat([self.content_ids, torch.tensor(quote[:1])])
            tid, p = self._pick(logits, allowed)
            conf *= p
            if out and tid == quote[0]:
                logits = feed(quote)
                return self.tok.decode(out), logits, conf
            out.append(tid)
            logits = feed([tid])
        logits = feed(quote)
        return self.tok.decode(out), logits, conf

    def place_from(self, feed: Feed, logits: torch.Tensor, cands: list[str]) -> tuple[str, torch.Tensor, float]:
        """Place name restricted to ``cands`` (see ``slm.infer.places``), then the closing quote.
        Each option is tokenized as in training: enc(name) + enc('"')."""
        quote = self.enc('"')
        k, logits, conf = self.choose_seqs(feed, logits, [self.enc(c) + quote for c in cands])
        return cands[k], logits, conf

    def integer(self, feed: Feed, logits: torch.Tensor, next_seg: str, allow_null: bool) -> tuple[int | None, torch.Tensor, float]:
        """Digits only, ended by the first token of the next structure segment (then forced)."""
        nxt = self.enc(next_seg)
        null = self.enc("null")
        digits: list[str] = []
        conf = 1.0
        inv = {v: k for k, v in self.digit_ids.items()}
        for _ in range(MAX_DIGITS + 1):
            extra = []
            if not digits and allow_null:
                extra = [null[0]]
            if digits:
                extra = [nxt[0]]
            more_digits = len(digits) < MAX_DIGITS and digits != ["0"]  # JSON: no leading zeros
            allowed = torch.cat([self.digit_tensor, torch.tensor(extra, dtype=torch.long)]) if more_digits else torch.tensor(extra)
            tid, p = self._pick(logits, allowed)
            conf *= p
            if not digits and allow_null and tid == null[0]:
                logits = feed(null)
                return None, feed(nxt), conf
            if digits and tid == nxt[0]:
                return int("".join(digits)), feed(nxt), conf
            digits.append(inv[tid])
            logits = feed([tid])
        return int("".join(digits)), feed(nxt), conf

    # ------------------------------------------------------------------ the whole object
    def decode(self, feed: Feed, logits: torch.Tensor, place_cands: list[str] | None = None) -> tuple[dict, float, list[int]]:
        """``logits`` are the next-token logits after the prompt (ending in <|asst|>).
        ``place_cands``: if given, every place must be one of them (copy constraint, ``slm.infer.places``).
        Returns (json object, confidence, emitted token ids)."""
        emitted: list[int] = []

        def f(ids: list[int]) -> torch.Tensor:
            emitted.extend(ids)
            return feed(ids)

        conf = 1.0
        out: dict = {}
        logits = f(self.enc('{"deliver": ['))
        dl: list[str] = []
        remaining = list(DELIVER)
        while True:
            k, logits, c = self.choose(f, logits, [f'"{d}"' for d in remaining])
            conf *= c
            dl.append(remaining[k])
            remaining = remaining[k + 1:]  # canonical order, no repeats
            if not remaining or len(dl) >= MAX_DELIVER:
                logits = f(self.enc('], "places": ['))
                break
            k, logits, c = self.choose(f, logits, [", ", '], "places": ['])
            conf *= c
            if k == 1:
                break
        out["deliver"] = dl
        used: set[str] = set()  # a place is either wanted or excluded, not both
        for key, closer in (("places", '], "not_places": ['), ("not_places", '], "days": ')):
            vals: list[str] = []
            n_items = 0  # strings written, repeats included: the cap must hold even if the model repeats a name
            left = None if place_cands is None else [c for c in place_cands if c not in used]
            if left is not None and not left:
                k, logits = 1, f(self.enc(closer))
            else:
                k, logits, c = self.choose(f, logits, ['"', closer])
                conf *= c
            while k == 0:
                if left is None:
                    s, logits, c = self.free_string(f, logits)
                else:
                    s, logits, c = self.place_from(f, logits, left)
                    left = [x for x in left if x != s]
                conf *= c
                n_items += 1
                if s.strip() and s.strip() not in vals:
                    vals.append(s.strip())
                    used.add(s.strip())
                if n_items >= MAX_PLACES or (left is not None and not left):
                    logits = f(self.enc(closer))
                    break
                k, logits, c = self.choose(f, logits, [", ", closer])
                conf *= c
                if k == 0:
                    logits = f(self.enc('"'))
            out[key] = vals
        out["days"], logits, c = self.integer(f, logits, ', "party": ', allow_null=True)
        conf *= c
        k, logits, c = self.choose(f, logits, ["null", '{"adults": '])
        conf *= c
        if k == 0:
            out["party"] = None
            logits = f(self.enc(', "budget_max": '))
        else:
            a, logits, c1 = self.integer(f, logits, ', "children": ', allow_null=False)
            ch, logits, c2 = self.integer(f, logits, "}", allow_null=False)
            conf *= c1 * c2
            out["party"] = {"adults": a, "children": ch}
            logits = f(self.enc(', "budget_max": '))
        out["budget_max"], logits, c = self.integer(f, logits, ', "tier": ', allow_null=True)
        conf *= c
        k, logits, c = self.choose(f, logits, ["null", "3", "4", "5"])
        conf *= c
        out["tier"] = [None, 3, 4, 5][k]
        f(self.enc("}"))
        return out, conf, emitted


def build_segments(gold: dict) -> list[str]:
    """Canonical segments, mirroring ``JobADecoder.decode`` exactly."""
    seg = ['{"deliver": [']
    dl = [d for d in DELIVER if d in gold["deliver"]][:MAX_DELIVER] or ["question"]
    for i, d in enumerate(dl):
        seg.append(f'"{d}"')
        if i < len(dl) - 1:
            seg.append(", ")
        else:
            seg.append('], "places": [')
    for key, closer in (("places", '], "not_places": ['), ("not_places", '], "days": ')):
        vals = gold.get(key) or []
        vals = vals[:MAX_PLACES]
        if not vals:
            seg.append(closer)
            continue
        for i, p in enumerate(vals):
            seg += ['"', p, '"']
            seg.append(", " if i < len(vals) - 1 else closer)
    seg += ["null" if gold.get("days") is None else str(int(gold["days"])), ', "party": ']
    party = gold.get("party")
    if party is None:
        seg += ["null", ', "budget_max": ']
    else:
        seg += ['{"adults": ', str(int(party.get("adults") or 0)), ', "children": ',
                str(int(party.get("children") or 0)), "}", ', "budget_max": ']
    seg += ["null" if gold.get("budget_max") is None else str(int(gold["budget_max"])), ', "tier": ']
    seg += ["null" if gold.get("tier") is None else str(int(gold["tier"])), "}"]
    return seg


def segments_text(gold: dict) -> str:
    return "".join(build_segments(gold))


def safe_conf(c: float) -> float:
    return 0.0 if (c != c or math.isinf(c)) else max(0.0, min(1.0, c))
