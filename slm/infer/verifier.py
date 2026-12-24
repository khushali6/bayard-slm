"""Job B: check every number and name in an answer against the package records.

Used twice:
* at inference (``enforce``): any sentence with a number or a name that is not
  in the record(s) it cites, a citation to an unknown/draft record, or a draft
  package's title is removed. If nothing survives, the answer becomes "unsure".
* at evaluation (``audit``): the same checks produce the Part 3 metrics.
"""
from __future__ import annotations

import json
import re

CITE = re.compile(r"\[([A-Za-z]+_[A-Za-z0-9]+)\]")
NUM = re.compile(r"(?<![A-Za-z_])\d[\d,]*(?:\.\d+)?")
NAME_SPAN = re.compile(r"(?:[A-Z][\w'’]*|&|of|the|and|de|la|\d+[NnDd])(?:\s+(?:[A-Z][\w'’]*|&|of|the|and|de|la|\d+[NnDd]))+")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[(\"'₹0-9])")
UNSURE = "I am unsure: these package records do not support an answer. Please check with our team."
STOP_START = {"The", "Yes", "No", "It", "This", "These", "That", "Please", "Both", "Sorry", "However", "Also", "Your",
              "Its", "There", "I", "We", "You", "None", "Neither", "For", "In", "On", "At"}


def _is_draft(rec: dict) -> bool:
    return "draft" in str(rec.get("status", "")).lower()


def _strings(obj) -> list[str]:
    if isinstance(obj, dict):
        return [s for v in obj.values() for s in _strings(v)] + [str(k) for k in obj.keys()]
    if isinstance(obj, list):
        return [s for v in obj for s in _strings(v)]
    return [] if obj is None else [str(obj)]


def norm_num(s: str) -> str:
    s = s.replace(",", "")
    if "." in s:
        try:
            f = float(s)
            return str(int(f)) if f.is_integer() else str(f)
        except ValueError:
            return s
    return str(int(s)) if s.isascii() and s.isdigit() else s


def record_numbers(rec: dict) -> set[str]:
    out = set()
    for s in _strings(rec):
        if s == rec.get("id"):
            continue
        for m in NUM.findall(s):
            out.add(norm_num(m))
    return out


def record_text(rec: dict) -> str:
    return " ".join(_strings(rec)).lower()


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT.split(text.strip()) if s.strip()]


def name_spans(sentence: str) -> list[str]:
    body = CITE.sub(" ", sentence)
    spans = []
    for m in NAME_SPAN.finditer(body):
        words = m.group(0).split()
        while words and (words[0] in STOP_START or words[0] in {"&", "of", "the", "and", "de", "la"}):
            words = words[1:]
        while words and words[-1] in {"&", "of", "the", "and", "de", "la"}:
            words = words[:-1]
        if sum(1 for w in words if w[:1].isupper()) >= 2:
            spans.append(" ".join(words))
    return spans


def check_sentence(sentence: str, records: list[dict]) -> dict:
    by_id = {str(r.get("id")): r for r in records}
    live = {i: r for i, r in by_id.items() if not _is_draft(r)}
    drafts = [r for r in records if _is_draft(r)]
    cited = CITE.findall(sentence)
    body = CITE.sub(" ", sentence)
    nums = [norm_num(n) for n in NUM.findall(body)]
    names = name_spans(sentence)
    problems = []
    if any(c not in live for c in cited):
        problems.append("cites unknown or draft record")
    low = sentence.lower()
    live_titles = [str(r.get("title", "")).lower() for r in live.values()]
    for d in drafts:
        dt = str(d.get("title") or "").lower()
        title_hit = dt and dt in low and not any(dt in lt and lt in low for lt in live_titles)
        if str(d.get("id", "")).lower() in low or title_hit:
            problems.append("mentions a draft package")
    src = [live[c] for c in cited if c in live]
    if (nums or names) and not src:
        problems.append("fact without citation")
    allowed_nums = set().union(*[record_numbers(r) for r in src]) if src else set()
    bad_nums = [n for n in nums if n not in allowed_nums]
    if src and bad_nums:
        problems.append(f"numbers not in cited records: {bad_nums}")
    all_text = " ".join(record_text(r) for r in src)
    bad_names = [n for n in names if n.lower() not in all_text]
    if src and bad_names:
        problems.append(f"names not in cited records: {bad_names}")
    any_text = " ".join(record_text(r) for r in live.values())
    any_nums = set().union(*[record_numbers(r) for r in live.values()]) if live else set()
    return {
        "sentence": sentence, "cited": cited, "nums": nums, "names": names, "problems": problems,
        "unsupported": bool([n for n in nums if n not in any_nums] or [n for n in names if n.lower() not in any_text]),
        "draft": any("draft" in p for p in problems),
    }


def enforce(answer: str, records: list[dict]) -> tuple[str, list[dict]]:
    checks = [check_sentence(s, records) for s in split_sentences(answer)]
    kept = [c["sentence"] for c in checks if not c["problems"]]
    if not kept or all(not CITE.search(k) and NUM.search(CITE.sub(" ", k)) for k in kept):
        return UNSURE, checks
    return " ".join(kept), checks


def audit(answer: str, records: list[dict]) -> dict:
    """Metrics for one final answer (Part 3 targets)."""
    checks = [check_sentence(s, records) for s in split_sentences(answer)]
    n_cit = sum(len(c["cited"]) for c in checks)
    true_cit = sum(len(c["cited"]) for c in checks if c["cited"] and not c["problems"])
    return {
        "unsupported": any(c["unsupported"] or ("fact without citation" in c["problems"]) for c in checks),
        "citations": n_cit,
        "true_citations": true_cit,
        "draft_shown": any(c["draft"] for c in checks),
        "unsure": "unsure" in answer.lower(),
    }


if __name__ == "__main__":
    recs = [{"id": "p_0142", "title": "Goa Escape 5N 6D", "status": "published", "days": 6,
             "tiers": {"3": 31000, "4": 38500, "5": None}},
            {"id": "p_0007", "title": "Goa Secret Deal", "status": "draft", "days": 6, "tiers": {"3": 1000}}]
    for a in ["The 4-star option of Goa Escape costs ₹38,500 per adult [p_0142].",
              "The 4-star option of Goa Escape costs ₹35,000 per adult [p_0142]. It is 6 days [p_0142].",
              "Goa Secret Deal costs ₹1,000 [p_0007]."]:
        print(json.dumps(enforce(a, recs)[0], ensure_ascii=False), audit(a, recs))
