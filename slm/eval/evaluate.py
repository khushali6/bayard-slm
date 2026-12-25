"""Score predictions against our own test set (Part 3 targets, Part 5 confidence intervals).

    python -m slm eval --preds preds/test.jsonl --gold data/jobs/test.jsonl --name finetuned
    python -m slm eval --preds preds/dev.jsonl --gold data/jobs/dev.jsonl --calibrate artifacts/final

Run predictions with ``--debug`` so confidences are present (needed for ECE / calibration).
Proportions get Wilson 95% intervals; ratios (true citations / citations) a bootstrap interval.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from ..infer.grammar import DELIVER
from ..infer.verifier import audit

FIELDS = ["places", "not_places", "days", "party", "budget_max", "tier"]
KEYS = {"deliver", "places", "not_places", "days", "party", "budget_max", "tier"}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def boot_ratio(num: list[float], den: list[float], iters: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    if not den or sum(den) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    n = len(num)
    vals = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        d = sum(den[i] for i in idx)
        if d:
            vals.append(sum(num[i] for i in idx) / d)
    vals.sort()
    return sum(num) / sum(den), vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def valid_json(obj) -> bool:
    if not isinstance(obj, dict) or set(obj) != KEYS:
        return False
    if not isinstance(obj["deliver"], list) or not obj["deliver"] or any(d not in DELIVER for d in obj["deliver"]):
        return False
    for k in ("places", "not_places"):
        if not isinstance(obj[k], list) or any(not isinstance(x, str) for x in obj[k]):
            return False
    for k in ("days", "budget_max"):
        if obj[k] is not None and not isinstance(obj[k], int):
            return False
    if obj["tier"] is not None and obj["tier"] not in (3, 4, 5):
        return False
    p = obj["party"]
    if p is not None and not (isinstance(p, dict) and set(p) == {"adults", "children"}
                              and all(isinstance(v, int) for v in p.values())):
        return False
    return True


def field_ok(f: str, pred, gold) -> bool:
    if f in ("places", "not_places"):
        return sorted(x.strip().lower() for x in pred or []) == sorted(x.strip().lower() for x in gold or [])
    if f == "party":
        if pred is None or gold is None:
            return pred is None and gold is None
        return pred.get("adults") == gold.get("adults") and (pred.get("children") or 0) == (gold.get("children") or 0)
    return pred == gold


def b_correct(answer: str, gold: dict) -> bool:
    """Did the answer get the gold facts right (with the right citation)?"""
    a = answer.replace(",", "").lower()
    facts = gold.get("gold_facts") or []
    if not facts:
        return "unsure" in a
    for rid, val in facts:
        if f"[{rid.lower()}]" not in a:
            return False
        if val == "tbc":
            if "to be confirmed" not in a:
                return False
        elif val == "no_tier":
            if "does not offer" not in a:
                return False
        elif val.replace(",", "").lower() not in a:
            return False
    return True


def ece(conf: list[float], correct: list[bool], bins: int = 10) -> tuple[float, list[dict]]:
    n = len(conf)
    out, e = [], 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(conf) if (lo <= c < hi) or (b == bins - 1 and c == 1.0)]
        if not idx:
            continue
        acc = sum(correct[i] for i in idx) / len(idx)
        avg = sum(conf[i] for i in idx) / len(idx)
        e += len(idx) / n * abs(acc - avg)
        out.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": len(idx), "conf": round(avg, 3), "acc": round(acc, 3)})
    return e, out


def score(preds: dict, gold: list[dict], subset=None) -> dict:
    A = [g for g in gold if g["job"] == "A" and (subset is None or subset(g))]
    Bx = [g for g in gold if g["job"] == "B" and (subset is None or subset(g))]
    res: dict = {"n_A": len(A), "n_B": len(Bx)}
    # ---------------- Job A
    if A:
        ok_json = [valid_json(preds.get(g["id"], {}).get("json")) for g in A]
        res["A_valid_json"] = wilson(sum(ok_json), len(A))
        per = {}
        for f in FIELDS:
            k = sum(field_ok(f, (preds.get(g["id"], {}).get("json") or {}).get(f), g["gold"][f]) for g in A)
            per[f] = wilson(k, len(A))
        res["A_fields"] = per
        dl = [sorted((preds.get(g["id"], {}).get("json") or {}).get("deliver") or []) == sorted(g["gold"]["deliver"]) for g in A]
        res["A_deliver_exact"] = wilson(sum(dl), len(A))
        exact = [all(field_ok(f, (preds.get(g["id"], {}).get("json") or {}).get(f), g["gold"][f]) for f in FIELDS) and d
                 for g, d in zip(A, dl)]
        res["A_all_fields_exact"] = wilson(sum(exact), len(A))
        confs = [preds.get(g["id"], {}).get("conf") for g in A]
        if all(c is not None for c in confs):
            e, table = ece(confs, exact)
            res["A_ece"], res["A_reliability"] = e, table
    # ---------------- Job B
    if Bx:
        audits = [audit(preds.get(g["id"], {}).get("answer", ""), g["records"]) for g in Bx]
        res["B_unsupported"] = wilson(sum(a["unsupported"] for a in audits), len(Bx))
        res["B_true_citations"] = boot_ratio([a["true_citations"] for a in audits], [a["citations"] for a in audits])
        res["B_draft_shown"] = sum(a["draft_shown"] for a in audits)
        corr = [b_correct(preds.get(g["id"], {}).get("answer", ""), g) for g in Bx]
        res["B_correct"] = wilson(sum(corr), len(Bx))
        res["B_unsure_rate"] = wilson(sum(a["unsure"] for a in audits), len(Bx))
        answered = [(c, a) for c, a in zip(corr, audits) if not a["unsure"]]
        res["B_correct_when_answered"] = wilson(sum(c for c, _ in answered), len(answered))
        confs = [preds.get(g["id"], {}).get("conf") for g in Bx]
        if all(c is not None for c in confs):
            e, table = ece(confs, corr)
            res["B_ece"], res["B_reliability"] = e, table
    return res


def fmt(t) -> str:
    if isinstance(t, (list, tuple)) and len(t) == 3:
        if t[0] != t[0]:  # nan: nothing to measure (e.g. no citations in any answer)
            return "n/a (none to measure)"
        return f"{100 * t[0]:.1f}% [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"
    return str(t)


def to_markdown(name: str, r: dict, r_ood: dict | None) -> str:
    rows = [("Job A valid JSON", "100%", "A_valid_json")]
    rows += [(f"Job A field: {f}", ">= 85%", ("A_fields", f)) for f in FIELDS]
    rows += [("Job A deliver exactly right", ">= 80%", "A_deliver_exact"),
             ("Job A whole JSON exactly right", "-", "A_all_fields_exact"),
             ("Job B answers with a number/name not in records", "<= 1%", "B_unsupported"),
             ("Job B citations that are true", ">= 95%", "B_true_citations"),
             ("Job B answers showing a draft package", "0", "B_draft_shown"),
             ("Job B answer correct (gold facts + citation)", "-", "B_correct"),
             ("Job B says unsure", "-", "B_unsure_rate"),
             ("Job B correct when it does answer", "-", "B_correct_when_answered")]

    def get(r, k):
        if r is None:
            return None
        return r.get(k[0], {}).get(k[1]) if isinstance(k, tuple) else r.get(k)

    out = [f"### {name}", "", f"n = {r['n_A']} Job A, {r['n_B']} Job B (95% CI in brackets)", "",
           "| metric | target | all test | held-out phrasing only |", "|---|---|---|---|"]
    for label, target, k in rows:
        v, vo = get(r, k), get(r_ood, k)
        out.append(f"| {label} | {target} | {fmt(v) if v is not None else '-'} | {fmt(vo) if vo is not None else '-'} |")
    for j in ("A", "B"):
        if f"{j}_ece" in r:
            out.append(f"\nECE Job {j}: **{r[f'{j}_ece']:.3f}** (10 bins). Reliability: " +
                       ", ".join(f"{b['bin']}: n={b['n']} conf={b['conf']} acc={b['acc']}" for b in r[f"{j}_reliability"]))
    return "\n".join(out) + "\n"


def worst_failures(preds: dict, gold: list[dict], n: int = 10) -> str:
    """Wrong answers sorted by how confident the model was (confident and wrong = worst)."""
    rows = []
    for g in gold:
        p = preds.get(g["id"], {})
        if g["job"] == "A":
            pj = p.get("json") or {}
            bad = [f for f in FIELDS if not field_ok(f, pj.get(f), g["gold"][f])]
            if sorted(pj.get("deliver") or []) != sorted(g["gold"]["deliver"]):
                bad.append("deliver")
            if bad:
                rows.append((p.get("conf", 0.0), g, f"wrong {', '.join(bad)}", json.dumps(pj, ensure_ascii=False),
                             json.dumps(g["gold"], ensure_ascii=False), g["message"]))
        else:
            a = audit(p.get("answer", ""), g["records"])
            ok = b_correct(p.get("answer", ""), g)
            if a["unsupported"] or a["draft_shown"] or not ok:
                why = "unsupported fact" if a["unsupported"] else ("draft shown" if a["draft_shown"] else "missed gold fact")
                rows.append((p.get("conf", 0.0) + (1 if a["unsupported"] or a["draft_shown"] else 0), g, why,
                             p.get("answer", ""), g["gold_answer"], g["question"]))
    rows.sort(key=lambda r: -r[0])
    out = [f"# {n} worst failures (most confident first)", "", "| # | id | job | input | problem | model | gold | conf |",
           "|---|---|---|---|---|---|---|---|"]
    for i, (c, g, why, pred, gl, inp) in enumerate(rows[:n], 1):
        cell = lambda x: str(x).replace("|", "\\|").replace("\n", " ")[:220]  # noqa: E731
        out.append(f"| {i} | {g['id']} | {g['job']} | {cell(inp)} | {why} | {cell(pred)} | {cell(gl)} | {min(c, 1.0):.2f} |")
    out.append(f"\n{len(rows)} failures in total. Why each happened: see REPORT.md, Part 5.")
    return "\n".join(out) + "\n"


def calibrate(preds: dict, gold: list[dict], min_band_precision: float = 0.5, band: int = 25,
              report_target: float = 0.9) -> dict:
    """Pick the Job B confidence below which we answer "unsure" (on the dev set).

    Rule: answer only when the model is more likely right than wrong. The answers the checker kept are sorted by
    confidence and cut into bands of ``band`` answers; the threshold is the lower edge of the lowest band whose
    precision is >= ``min_band_precision`` while every band above it is too. Answers the checker already turned
    into "unsure" are not affected by the threshold and are left out.

    The file also records what a fixed precision target (``report_target``, e.g. 90% of answered questions
    right) would have cost in coverage, so that the choice can be judged."""
    Bx = [g for g in gold if g["job"] == "B" and g["id"] in preds]
    kept = sorted((preds[g["id"]].get("conf", 0.0), bool(b_correct(preds[g["id"]].get("answer", ""), g)))
                  for g in Bx if "unsure" not in preds[g["id"]].get("answer", "").lower())
    n = len(kept)
    bands = [kept[i:i + band] for i in range(0, n, band)]
    if len(bands) > 1 and len(bands[-1]) < band // 2:  # fold a small last band into the one before
        bands[-2] += bands.pop()
    prec = [sum(c for _, c in b) / len(b) for b in bands]
    start = len(bands)
    for i in range(len(bands) - 1, -1, -1):
        if prec[i] < min_band_precision:
            break
        start = i
    thr = bands[start][0][0] if start < len(bands) else 1.01
    answered = [c for conf, c in kept if conf >= thr]
    # what a fixed precision target would have cost
    pts = sorted((preds[g["id"]].get("conf", 0.0), bool(b_correct(preds[g["id"]].get("answer", ""), g))) for g in Bx)
    t_thr, t_cov = None, 0.0
    for i in range(len(pts)):
        above = pts[i:]
        if sum(c for _, c in above) / len(above) >= report_target:
            t_thr, t_cov = pts[i][0], len(above) / len(pts)
            break
    return {"job_b_unsure_below": thr, "rule": f"lowest band of {band} kept answers with precision >= "
            f"{min_band_precision}, all bands above too", "n_dev_B": len(Bx), "n_kept_by_checker": n,
            "bands": [{"conf_from": b[0][0], "conf_to": b[-1][0], "n": len(b), "precision": round(p, 3)}
                      for b, p in zip(bands, prec)],
            "dev_precision_answered": sum(answered) / max(1, len(answered)),
            "dev_coverage": len(answered) / max(1, len(Bx)),
            f"threshold_for_{int(report_target * 100)}pct_precision": t_thr,
            f"coverage_at_{int(report_target * 100)}pct_precision": t_cov}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--name", default="model")
    ap.add_argument("--out", default="docs/results")
    ap.add_argument("--calibrate", default=None, help="model dir: write calibration.json from these (dev) predictions")
    ap.add_argument("--only-predicted", action="store_true",
                    help="score only the gold lines that have a prediction (a run on part of the test set)")
    a = ap.parse_args(argv)
    preds = {p["id"]: p for p in map(json.loads, open(a.preds, encoding="utf-8"))}
    gold = [json.loads(line) for line in open(a.gold, encoding="utf-8")]
    if a.only_predicted:
        gold = [g for g in gold if g["id"] in preds]
    if a.calibrate:
        cal = calibrate(preds, gold)
        Path(a.calibrate, "calibration.json").write_text(json.dumps(cal, indent=1))
        print(cal)
        return
    r = score(preds, gold)
    r_ood = score(preds, gold, subset=lambda g: g.get("ood"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}.json").write_text(json.dumps({"all": r, "ood": r_ood}, indent=1))
    md = to_markdown(a.name, r, r_ood)
    (out / f"{a.name}.md").write_text(md)
    (out / f"{a.name}_worst.md").write_text(worst_failures(preds, gold))
    print(md)


if __name__ == "__main__":
    main()
