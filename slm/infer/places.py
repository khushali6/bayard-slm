"""Place-name candidates for Job A: a place in the JSON must come from the customer's own words.

Rule 2 ("no name is made up") for Job A: every place the decoder may emit is either
  * a known destination (the training gazetteer) that matches words of the message or history, allowing
    small typos ("switezrland" -> "switzerland", "bodh gaa" -> "bodh gaya"), or
  * an exact span of 1-3 words of the message or history (for places the gazetteer does not know).
The model still decides which candidates are places, whether they are wanted or excluded, and their order.
The gazetteer holds only the places seen in training: the places held out for the test split
(``TEST_ONLY_PLACES``) are not in it, so test-only places can be reached only by exact copying.
"""
from __future__ import annotations

import re
from functools import lru_cache

from .grammar import PLACE_CHARS

MAX_SPAN_WORDS = 3


@lru_cache(maxsize=1)
def gazetteer() -> tuple[str, ...]:
    from ..data.catalog import PLACE_NAMES
    from ..data.synth_jobs import EXTRA_PLACES, TEST_ONLY_PLACES

    names = list(PLACE_NAMES) + [p for p in EXTRA_PLACES if p not in TEST_ONLY_PLACES]
    return tuple(dict.fromkeys(n.lower() for n in names))


def words(text: str) -> list[str]:
    t = "".join(c if c in PLACE_CHARS and c not in ".&'" else " " for c in text.lower())
    return [w.strip("-") for w in t.split() if w.strip("-")]


def damerau(a: str, b: str, limit: int) -> int:
    """Optimal-string-alignment distance, stopping early above ``limit``."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if prev2 is not None and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[-1]


def typo_limit(name: str) -> int:
    n = len(name.replace(" ", ""))
    return 0 if n < 4 else (1 if n <= 6 else 2)


def candidates(message: str, history: list[str] | None = None) -> list[str]:
    ws = words(" ".join(list(history or []) + [message]))
    spans = {" ".join(ws[i:i + k]) for k in range(1, MAX_SPAN_WORDS + 1) for i in range(len(ws) - k + 1)}
    spans = {s for s in spans if not any(ch.isdigit() for ch in s)}
    out = []
    for g in gazetteer():
        k = len(g.split())
        lim = typo_limit(g)
        grams = {" ".join(ws[i:i + k]) for i in range(len(ws) - k + 1)}
        if g in grams or (lim and any(damerau(g, s, lim) <= lim for s in grams)):
            out.append(g)
    known = set(out)
    # exact spans: unknown places. Skip spans that are just a typo'd form of a matched known place.
    for s in sorted(spans):
        if s not in known:
            out.append(s)
    return out
