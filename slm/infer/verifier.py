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


CLAUSE_SPLIT = re.compile(r";|\band\b|,\s*(?=which|while|but|so)\b")
DAYS = re.compile(r"(?<![\w,])(\d+)[- ]days?\b", re.I)
STAR = re.compile(r"(\d)[- ]star", re.I)
PRICE = re.compile(r"₹\s?(\d[\d,]*)")


def _subjects(clause: str, live: list[dict]) -> list[dict]:
    """The visible records a clause names by title. A title inside a longer named title does not count
    ("Alibaug Weekender" inside "Mahabaleshwar & Alibaug Weekender")."""
    low = clause.lower()
    hits = [r for r in live if r.get("title") and str(r["title"]).lower() in low]
    titles = [str(r["title"]).lower() for r in hits]
    out = []
    for r, t in zip(hits, titles):
        longer = [u for u in titles if u != t and t in u]
        # count it only if it also occurs outside every longer named title
        rest = low
        for u in longer:
            rest = rest.replace(u, " ")
        if not longer or t in rest:
            out.append(r)
    return out


def typed_problems(sentence: str, recs: list[dict], live: list[dict] | None = None) -> list[str]:
    """Facts with a type are checked against the right field, not just "the number is somewhere in the record":
    a day count must be the record's days, an N-star price its N-star price, an N-star hotel its N-star hotel.
    ("Cheapest" is not checked: which packages it ranges over depends on the question.) Each clause ("A costs X and B costs Y") is checked on
    its own, against the record it names; naming one package while citing another is a problem."""
    if not recs:
        return []
    live = live if live is not None else recs
    out = []
    body = CITE.sub(" ", sentence)
    cited_ids = {str(r.get("id")) for r in recs}
    for clause in CLAUSE_SPLIT.split(body):
        subj = _subjects(clause, live)
        for t in {str(r.get("title")).lower() for r in subj}:  # packages can share a title: citing one is enough
            if not any(str(r.get("id")) in cited_ids for r in subj if str(r.get("title")).lower() == t):
                out.append(f"names {t!r} but does not cite it")
        about = [r for r in subj if str(r.get("id")) in cited_ids] or (recs if not subj else [])
        for d in DAYS.findall(clause):
            if not any(str(r.get("days")) == str(int(d)) for r in about):
                out.append(f"day count {d} is not the record's days")
        stars, prices = STAR.findall(clause), [norm_num(x) for x in PRICE.findall(clause)]
        for k, pr in enumerate(prices):
            st = stars[min(k, len(stars) - 1)] if stars else None
            if st:
                ok = any(str((r.get("tiers") or {}).get(st)) == pr for r in about)
            else:
                ok = any(str(v) == pr for r in about for v in (r.get("tiers") or {}).values())
            if not ok:
                out.append(f"price {pr} is not the record's price" + (f" for {st}-star" if st else ""))
        if stars and re.search(r"\b(uses|stays? at|hotel)\b", clause, re.I):
            low = clause.lower()
            if not any((r.get("hotels") or {}).get(stars[0])
                       and str((r.get("hotels") or {}).get(stars[0])).lower() in low for r in about):
                out.append(f"hotel is not the record's {stars[0]}-star hotel")
    return out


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
    if src:
        problems += typed_problems(sentence, src, list(live.values()))
    any_text = " ".join(record_text(r) for r in live.values())
    any_nums = set().union(*[record_numbers(r) for r in live.values()]) if live else set()
    return {
        "sentence": sentence, "cited": cited, "nums": nums, "names": names, "problems": problems,
        "unsupported": bool([n for n in nums if n not in any_nums] or [n for n in names if n.lower() not in any_text]
                            or typed_problems(sentence, list(live.values()), list(live.values()))),
        "draft": any("draft" in p for p in problems),
    }


def _with_citations(sentence: str, ids: list[str]) -> str:
    body = CITE.sub("", sentence).rstrip()
    body = re.sub(r"\s+([.,;:!?])", r"\1", body)
    end = body[-1] if body and body[-1] in ".!?" else ""
    body = body[:-1].rstrip() if end else body
    return body + " " + "".join(f"[{i}]" for i in ids) + end


def repair_citation(sentence: str, records: list[dict]) -> str | None:
    """Re-cite a sentence whose facts are all in the records but that names the wrong record id.

    The model often writes the right fact and copies a wrong id (the ids are 4 random digits). The facts
    are not changed: the sentence is kept only if it passes every check (numbers, names, typed facts)
    against exactly ONE visible record, or, for a comparison, exactly one pair of records that it both
    names. A sentence with a wrong number, day count, price or hotel has no such record and stays deleted."""
    live = [str(r.get("id")) for r in records if not _is_draft(r)]
    base = check_sentence(sentence, records)
    if base["draft"] or not (base["nums"] or base["names"]):
        return None
    for size in (1, 2):
        if size == 1:
            groups = [[a] for a in live]
        else:  # a comparison: both records must be named in the sentence, each clause is checked on its own
            low = sentence.lower()
            named = [str(r.get("id")) for r in records if not _is_draft(r) and r.get("title")
                     and str(r.get("title")).lower() in low]
            groups = [[a, b] for i, a in enumerate(named) for b in named[i + 1:]]
        ok = [g for g in groups if not check_sentence(_with_citations(sentence, g), records)["problems"]]
        if len(ok) == 1:
            return _with_citations(sentence, ok[0])
        if len(ok) > 1:
            return None  # ambiguous: do not guess
    return None


# A sentence without a citation states no fact from a record, so it may only be an honest refusal
# ("No package here fits within your budget.", "Please check with our team."). Anything else uncited, such as
# stray JSON or a general claim, is dropped. No gold answer in dev or test loses a sentence to this rule.
REFUSAL = re.compile(r"\b(no package|unsure|not sure|check with our team|do(es)? not|don't|doesn't|none of|"
                     r"not (list|include|mention|available|support)|cannot|can't)\b", re.I)
CODE_CHARS = re.compile(r"[{}<>\[\]|\\]")


def uncited_ok(sentence: str) -> bool:
    return bool(REFUSAL.search(sentence)) and not CODE_CHARS.search(sentence)


def enforce(answer: str, records: list[dict], repair: bool = True) -> tuple[str, list[dict]]:
    checks = []
    for s in split_sentences(answer):
        c = check_sentence(s, records)
        if c["problems"] and repair:
            fixed = repair_citation(s, records)
            if fixed is not None:
                c = dict(check_sentence(fixed, records), repaired_from=s)
        checks.append(c)
    for c in checks:
        if not c["problems"] and not c["cited"] and not uncited_ok(c["sentence"]):
            c["problems"] = c["problems"] + ["uncited sentence that is not a refusal"]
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
