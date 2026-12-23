"""Clean the raw pre-training text: personal data, junk, exact and near duplicates.

    python -m slm.data.clean --raw data/raw --out data/clean --workers 4

Per document, in order:
 1. normalise (NFC, control characters, runs of blank lines)
 2. personal data: e-mail addresses, phone numbers (international, Indian mobile, US style,
    Indian landline) and 12-digit Aadhaar-like numbers are replaced by [email] / [phone] / [id]
 3. junk filters (Gopher-style heuristics): too short, too few letters, many repeated lines,
    odd mean word length, code/boilerplate markers
 4. exact duplicates (hash of the lower-cased, whitespace-collapsed text), across all sources
 5. near duplicates: MinHash over word 5-grams (64 hashes, 8 bands x 8 rows, ~0.77 Jaccard),
    for the web/wiki/news sources
Counts for every reason go to data/clean/clean_stats.json (reported in REPORT.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
import zlib
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONES = [
    re.compile(r"(?<![\w])\+\d{1,3}[\s-]?\(?\d{1,4}\)?(?:[\s-]?\d){6,11}(?!\d)"),  # +91 98450 12345, +1 (415) 555 0100
    re.compile(r"(?<![\w₹.])(?<!\d,)[6-9]\d{4}[\s-]?\d{5}(?!\d|,\d)"),  # Indian mobile 98450 12345 / 9845012345
    re.compile(r"(?<![\w₹.])(?<!\d,)\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d|,\d)"),  # (415) 555-0100
    re.compile(r"(?<![\w₹.])(?<!\d,)0\d{2,4}[\s-]\d{6,8}(?!\d|,\d)"),  # 080-12345678
]
AADHAAR = re.compile(r"(?<![\d.])(?<!\d,)[2-9]\d{3}\s\d{4}\s\d{4}(?!\d|[.,]\d)")  # Aadhaar never starts with 0/1
YEAR = re.compile(r"(1[89]|20)\d\d")


def _id_sub(m: re.Match) -> str:
    # "1990 1991 1992" (years in tables and lists) is not an ID number
    return m.group(0) if all(YEAR.fullmatch(g) for g in m.group(0).split()) else "[id]"
CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
BAD_MARKERS = ["lorem ipsum", "{{", "}}", "function(", "javascript", "cookie policy", "</div>", "&nbsp;"]
NEAR_DUP_SOURCES = {"fineweb-edu", "wikipedia-en", "indiccorp-v2-en"}
SHORT_OK = {"phinc", "synthetic-travel"}

N_PERM, BANDS, ROWS, SHINGLE = 64, 8, 8, 5
_P = np.uint64((1 << 61) - 1)
_rng = np.random.default_rng(20261222)
_A = _rng.integers(1, 1 << 31, N_PERM, dtype=np.uint64)
_B = _rng.integers(0, 1 << 31, N_PERM, dtype=np.uint64)


def normalise(t: str) -> str:
    t = unicodedata.normalize("NFC", t)
    t = CTRL.sub("", t).replace("\r\n", "\n")
    t = re.sub(r"[ \t]+\n", "\n", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def scrub_pii(t: str, c: Counter) -> str:
    t, n = EMAIL.subn("[email]", t)
    c["pii_email"] += n
    for rx in PHONES:
        t, n = rx.subn("[phone]", t)
        c["pii_phone"] += n
    ids = sum(1 for m in AADHAAR.finditer(t) if _id_sub(m) == "[id]")
    if ids:
        t = AADHAAR.sub(_id_sub, t)
    c["pii_id_number"] += ids
    return t


def junk_reason(t: str, src: str) -> str | None:
    if len(t) < (10 if src in SHORT_OK else 200):
        return "too_short"
    if src in SHORT_OK:
        return None
    non_space = sum(1 for ch in t if not ch.isspace())
    letters = sum(1 for ch in t if ch.isalpha())
    if non_space == 0 or letters / non_space < 0.6:
        return "few_letters"
    words = t.split()
    mwl = sum(len(w) for w in words) / max(1, len(words))
    if mwl < 3 or mwl > 10:
        return "odd_word_length"
    lines = [ln.strip() for ln in t.split("\n") if ln.strip()]
    if len(lines) >= 5 and 1 - len(set(lines)) / len(lines) > 0.3:
        return "repeated_lines"
    low = t.lower()
    if sum(low.count(m) for m in BAD_MARKERS) >= 3:
        return "boilerplate_or_code"
    return None


def minhash(t: str) -> np.ndarray:
    words = t.lower().split()[:3000]
    if len(words) < SHINGLE:
        words = words + [""] * (SHINGLE - len(words))
    w = np.fromiter((zlib.crc32(x.encode()) for x in words), dtype=np.uint64, count=len(words))
    sh = np.zeros(len(w) - SHINGLE + 1, dtype=np.uint64)
    for k in range(SHINGLE):  # rolling polynomial combination of 5 word hashes
        sh = sh * np.uint64(1000003) + w[k:len(w) - SHINGLE + 1 + k]
    sh = sh & np.uint64(0xFFFFFFFF)
    with np.errstate(over="ignore"):
        hv = (np.outer(sh, _A) + _B) % _P  # [n_shingles, N_PERM]
    return hv.min(axis=0)


def process(item):
    src, t = item
    c = Counter()
    t = normalise(t)
    t = scrub_pii(t, c)
    reason = junk_reason(t, src)
    if reason:
        return None, reason, c, None, None
    key = hashlib.blake2b(" ".join(t.lower().split()).encode(), digest_size=12).digest()
    sig = minhash(t) if src in NEAR_DUP_SOURCES else None
    return t, None, c, key, sig


def iter_raw(raw: Path):
    for f in sorted(raw.glob("*.jsonl")):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                yield d.get("src", f.stem), d["text"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/clean")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Counter] = {}
    seen: set[bytes] = set()
    buckets = [dict() for _ in range(BANDS)]
    writers = {}
    with Pool(a.workers) as pool:
        items = iter_raw(Path(a.raw))
        srcs = []

        def tagged():
            for src, t in items:
                srcs.append(src)
                yield src, t

        for i, (text, reason, c, key, sig) in enumerate(pool.imap(process, tagged(), chunksize=64)):
            src = srcs[i]
            st = stats.setdefault(src, Counter())
            st["in_docs"] += 1
            st.update(c)
            if reason:
                st[f"drop_{reason}"] += 1
                continue
            if key in seen:
                st["drop_exact_duplicate"] += 1
                continue
            seen.add(key)
            if sig is not None:
                bands = [sig[b * ROWS:(b + 1) * ROWS].tobytes() for b in range(BANDS)]
                if any(bk in buckets[b] for b, bk in enumerate(bands)):
                    st["drop_near_duplicate"] += 1
                    continue
                for b, bk in enumerate(bands):
                    buckets[b][bk] = i
            if src not in writers:
                writers[src] = open(out / f"{src}.jsonl", "w", encoding="utf-8")
            writers[src].write(json.dumps({"text": text, "src": src}, ensure_ascii=False) + "\n")
            st["kept_docs"] += 1
            st["kept_chars"] += len(text)
            if i % 50000 == 0:
                print(f"[clean] {i} docs", flush=True)
    for w in writers.values():
        w.close()
    js = {k: dict(v) for k, v in stats.items()}
    (out / "clean_stats.json").write_text(json.dumps(js, indent=1))
    print(json.dumps(js, indent=1))


if __name__ == "__main__":
    main()
