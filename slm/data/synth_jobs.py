"""Script-generated training/test data for Job A (message -> JSON) and Job B
(question + records -> grounded answer with citations).

No hosted AI writes any of this. Diversity comes from many phrasing templates,
Hinglish fragments, abbreviations, random typos and random field orders.

Leak control: some phrasing templates and all test package records are only
used for the test split (``split="test"``), and the test catalogue has
different ids, hotel names and title words. ``slm.data.leakcheck`` then checks
for exact and near-duplicate overlap.

Assumption (documented in README): Job A describes the *current message*; the
history is context only and its fields are not copied (set ``carry_history``
to change this).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .catalog import DISPLAY, PLACE_NAMES, build_catalog, fmt_inr, render_record

DELIVER = ["list_trips", "open_trip", "compare", "cheapest", "price", "book", "question", "complaint", "smalltalk"]
FIELDS = ["deliver", "places", "not_places", "days", "party", "budget_max", "tier"]

# places that never appear in the catalogue: the model must learn to copy unseen names
EXTRA_PLACES = [
    "tawang", "ziro", "majuli", "cherrapunji", "coonoor", "yercaud", "kabini", "dandeli", "badami",
    "bhimtal", "chopta", "kedarnath", "badrinath", "lansdowne", "kasauli", "mcleodganj", "bir billing",
    "tirthan", "chitkul", "kaza", "pangong", "nubra", "sonmarg", "khajuraho", "orchha", "pachmarhi",
    "mandu", "bodh gaya", "puri", "konark", "vizag", "araku", "tirupati", "madurai", "kanyakumari",
    "mahabalipuram", "diu", "daman", "lakshadweep", "neil island", "port blair", "langkawi", "penang",
    "chiang mai", "siem reap", "ho chi minh city", "da nang", "boracay", "cebu", "seoul", "osaka",
    "kyoto", "prague", "vienna", "budapest", "barcelona", "lisbon", "santorini", "athens", "zurich",
    "interlaken", "lucerne", "edinburgh", "dublin", "reykjavik", "oslo", "helsinki", "zanzibar",
    "nairobi", "cape town", "sydney", "melbourne", "queenstown", "auckland", "fiji", "doha", "muscat",
    "tbilisi", "yerevan", "tashkent", "samarkand", "hong kong", "macau", "taipei", "jeju",
]
TEST_ONLY_PLACES = set(EXTRA_PLACES[::5])  # 1 in 5 unseen places appear only in the test split

HINGLISH_NUM = {1: "ek", 2: "do", 3: "teen", 4: "char", 5: "paanch", 6: "chhe", 7: "saat", 8: "aath"}


# ----------------------------------------------------------------------------- noise
ABBREV = {"please": ["pls", "plz", "pls", "plss"], "people": ["ppl", "ppl", "log"], "you": ["u"],
          "your": ["ur"], "thanks": ["thx", "thnx", "thanks"], "with": ["wid", "w/"], "trip": ["trp", "trip"],
          "package": ["pkg", "package", "packg"], "available": ["avlbl", "available"], "children": ["kids", "childrn"],
          "adults": ["adlts", "adults", "adult"], "budget": ["bdgt", "budget"], "options": ["optns", "options"]}


def typo_word(w: str, rng: random.Random) -> str:
    if len(w) < 4 or not w.isalpha():
        return w
    i = rng.randrange(1, len(w) - 1)
    op = rng.random()
    if op < 0.35:
        return w[:i] + w[i + 1:]  # drop
    if op < 0.7:
        return w[:i] + w[i + 1] + w[i] + w[i + 2:]  # swap
    if op < 0.85:
        return w[:i] + w[i] + w[i:]  # double
    return w[:i] + rng.choice("aeiou") + w[i + 1:]


def add_noise(text: str, rng: random.Random, protect: set[str] = frozenset(), level: float = 1.0) -> str:
    words = text.split(" ")
    out = []
    for w in words:
        lw = w.lower().strip(",.?!")
        if lw in ABBREV and rng.random() < 0.5 * level:
            w = w.lower().replace(lw, rng.choice(ABBREV[lw]))
        elif lw not in protect and rng.random() < 0.05 * level:
            w = typo_word(w, rng)
        out.append(w)
    s = " ".join(out)
    r = rng.random()
    if r < 0.55:
        s = s.lower()
    elif r < 0.62:
        s = s.upper() if len(s) < 40 else s
    if rng.random() < 0.3:
        s = s.rstrip(".?! ") + rng.choice(["", "!", "!!", "?", " pls", " :)", "..", " 🙏"])
    return s


def place_variant(p: str, rng: random.Random) -> str:
    disp = DISPLAY.get(p, p.title())
    r = rng.random()
    if r < 0.45:
        return p
    if r < 0.8:
        return disp
    if r < 0.92 and len(p) > 4 and " " not in p:
        return typo_word(p, rng)  # label stays canonical: the model learns to normalise
    return p.upper()


# ----------------------------------------------------------------------------- Job A
def days_phrase(d: int, rng: random.Random, test: bool) -> str:
    n = d - 1
    opts = [f"{n}n {d}d", f"{n}N {d}D", f"{n}N/{d}D", f"{d} days", f"{d} day", f"{d}d",
            f"{n} nights {d} days", f"{d} din", f"{d} days {n} nights", f"{n} nights"]
    if d == 7:
        opts += ["a week", "1 week", "ek hafta"]
    if d == 14:
        opts += ["2 weeks"]
    if test:
        opts += [f"{n}nts/{d}days", f"{d}-day", f"{d} dino ka"]
    return rng.choice(opts)


def party_phrase(adults: int, children: int, rng: random.Random, test: bool) -> str:
    tot = adults + children
    if children == 0:
        opts = [f"for {adults}", f"for {adults} of us", f"{adults} adults", f"{adults} ppl", f"{adults} people",
                f"hum {adults} log", f"{adults} pax", f"group of {adults}"]
        if adults == 1:
            opts = ["just me", "solo", "for 1", "1 adult", "only me", "akela"]
        if adults == 2:
            opts += ["couple", "me and my wife", "for 2", "hum dono", "me + husband", "2 of us"]
        if adults in HINGLISH_NUM:
            opts.append(f"{HINGLISH_NUM[adults]} log")
        if test:
            opts += [f"party of {adults}", f"{adults} grown ups"]
    else:
        kid = "kid" if children == 1 else "kids"
        opts = [f"{adults} adults {children} {kid}", f"{adults} adults + {children} children",
                f"{adults}A {children}C", f"family of {tot} with {children} {kid}",
                f"{adults} adult and {children} child" if children == 1 else f"{adults} adults and {children} children",
                f"{adults} bade {children} bachhe", f"we are {adults} adults with {children} {kid}"]
        if adults == 2:
            opts += [f"me, wife and {children} {kid}", f"couple with {children} {kid}"]
        if test:
            opts += [f"{adults} adults & {children} little ones"]
    return rng.choice(opts)


def budget_phrase(b: int, rng: random.Random, test: bool) -> str:
    k = b // 1000
    opts = [f"under {k}k", f"below {b}", f"budget {k}k", f"max {fmt_inr(b)}", f"₹{fmt_inr(b)} tak",
            f"{k}k ke andar", f"within ₹{k}k", f"upto {b}", f"less than {k}k", f"{b} wala",
            f"budget ₹{fmt_inr(b)}", f"not more than {k}000"]
    if b % 100000 == 0 or b % 50000 == 0:
        lakh = b / 100000
        ls = f"{lakh:g}"
        opts += [f"{ls} lakh max", f"under {ls}L", f"{ls} lakh tak", f"within {ls} lakhs"]
    if test:
        opts += [f"don't want to spend over {k}k", f"{k}k max hai"]
    return rng.choice(opts)


def tier_phrase(t: int, rng: random.Random, test: bool) -> str:
    opts = [f"{t} star", f"{t}-star", f"{t}*", f"{t} star hotel", f"{t} star wala", f"{t} star only",
            f"{t} star stay", f"hotel {t} star"]
    if test:
        opts += [f"{t} star property", f"{t}☆"]
    return rng.choice(opts)


def places_phrase(places: list[str], rng: random.Random, test: bool) -> str:
    vs = [place_variant(p, rng) for p in places]
    joined = vs[0] if len(vs) == 1 else (rng.choice([", ", " and ", " + ", " & ", " aur "]).join(vs))
    opts = [joined, f"trip to {joined}", f"{joined} trip", f"{joined} jana hai", f"in {joined}",
            f"{joined} package", f"going to {joined}", f"{joined} ghumna hai"]
    if test:
        opts += [f"thinking of {joined}", f"{joined} side"]
    return rng.choice(opts)


def not_places_phrase(nps: list[str], rng: random.Random, test: bool) -> str:
    vs = [place_variant(p, rng) for p in nps]
    joined = vs[0] if len(vs) == 1 else " or ".join(vs)
    opts = [f"no {joined}", f"not {joined}", f"skip {joined}", f"{joined} nahi", f"except {joined}",
            f"avoid {joined}", f"without {joined}", f"{joined} mat dalna", f"dont want {joined}"]
    if test:
        opts += [f"{joined} chhod ke", f"exclude {joined}"]
    return rng.choice(opts)


INTENT_PHRASES = {
    "list_trips": ["show trips", "any packages", "suggest some trips", "kuch options batao", "what do you have",
                   "need a trip", "plan a trip", "looking for a holiday", "options pls", "packages dikhao",
                   "want to go", "holiday plan karna hai", "", "", ""],
    "cheapest": ["cheapest pls", "sabse sasta", "lowest price", "cheapest one", "cheapest option",
                 "sasta wala", "most affordable"],
    "open_trip": ["show me details of {pid}", "open {pid}", "tell me more about {title}", "details of {title} pls",
                  "{pid} ka itinerary bhejo", "full details {pid}", "open the {title} package"],
    "compare": ["compare {a} and {b}", "{a} vs {b}", "which is better {a} or {b}", "{a} ya {b}, kaunsa better",
                "difference between {a} and {b} packages"],
    "price": ["how much", "kitne ka hai", "what's the cost", "price kya hai", "how much does it cost",
              "rate batao", "price pls"],
    "book": ["book it", "book karna hai", "i want to book", "confirm booking", "please book this",
             "go ahead and book", "lets book"],
    "question": ["is breakfast included?", "do we need a visa?", "is it safe in july?", "are pets allowed?",
                 "can we get veg food?", "is airport pickup there?", "what is the cancellation policy?",
                 "wifi milega?", "is the hotel near the beach?", "best time to visit?"],
    "complaint": ["my refund hasn't come yet", "the hotel was dirty", "driver was very rude",
                  "worst experience ever", "payment deducted but no booking", "nobody is answering my calls",
                  "room was not as shown", "you charged me twice"],
    "smalltalk": ["hi", "hello", "thanks!", "good morning", "ok bye", "you are very helpful", "hey there",
                  "namaste", "thank you so much", "cool"],
}
INTENT_PHRASES_TEST = {
    "list_trips": ["got anything", "kya options hai"], "cheapest": ["least expensive", "kam se kam price"],
    "price": ["total kitna hoga"], "book": ["finalise kar do"], "question": ["is lunch part of it?"],
    "complaint": ["very bad service"], "smalltalk": ["heyy"], "compare": ["{a} or {b}, which one"],
    "open_trip": ["more info on {pid}"],
}
GREETINGS = ["hi", "hello", "hey", "namaste", "hi team", "bhai", "sir", "hello ji"]
FILLERS = ["bhai", "yaar", "pls", "asap", "thanks", "jaldi batao", "ji"]


def sample_intent(rng: random.Random) -> list[str]:
    r = rng.random()
    combos = [
        (0.30, ["list_trips"]), (0.14, ["list_trips", "cheapest"]), (0.05, ["cheapest"]),
        (0.07, ["open_trip"]), (0.07, ["compare"]), (0.08, ["price"]), (0.04, ["open_trip", "price"]),
        (0.06, ["book"]), (0.07, ["question"]), (0.06, ["complaint"]), (0.06, ["smalltalk"]),
    ]
    acc = 0.0
    for p, c in combos:
        acc += p
        if r < acc:
            return c
    return ["list_trips"]


def pick_places(rng: random.Random, test: bool, k: int, exclude: set[str]) -> list[str]:
    pool = [p for p in PLACE_NAMES if p not in exclude]
    extra = [p for p in EXTRA_PLACES if p not in exclude and (test or p not in TEST_ONLY_PLACES)]
    out: list[str] = []
    while len(out) < k:
        p = rng.choice(extra if rng.random() < 0.25 else pool)
        if p not in out:
            out.append(p)
    return out


TEST_SNIPPETS = ["nts/", "-day", "dino ka", "party of", "grown ups", "little ones", "spend over", "k max hai",
                 "star property", "☆", "thinking of", " side", "chhod ke", "exclude", "got anything", "kya options hai",
                 "least expensive", "kam se kam price", "total kitna hoga", "finalise kar do", "lunch part of it",
                 "very bad service", "heyy", "which one", "more info on", "??", "budget friendly", "din ka kuch"]


def is_ood(text: str) -> bool:
    """True if the text uses a phrasing or a place that only the test split ever uses."""
    low = text.lower()
    return any(s in low for s in TEST_SNIPPETS) or any(p in low for p in TEST_ONLY_PLACES)


def gen_job_a(rng: random.Random, idx: int, split: str, catalog: list[dict], carry_history: bool = False) -> dict:
    test = split == "test"
    deliver = sample_intent(rng)
    gold = {"deliver": [d for d in DELIVER if d in deliver], "places": [], "not_places": [], "days": None,
            "party": None, "budget_max": None, "tier": None}
    frags: list[str] = []
    phrases = dict(INTENT_PHRASES)
    if test:
        phrases = {k: v + INTENT_PHRASES_TEST.get(k, []) for k, v in phrases.items()}

    search_like = any(d in deliver for d in ("list_trips", "cheapest", "price", "book", "compare", "open_trip"))
    if "compare" in deliver:
        a, b = pick_places(rng, test, 2, set())
        gold["places"] = [a, b]
        frags.append(rng.choice(phrases["compare"]).format(a=place_variant(a, rng), b=place_variant(b, rng)))
    if "open_trip" in deliver:
        pkg = rng.choice(catalog)
        t = rng.choice(phrases["open_trip"])
        frags.append(t.format(pid=pkg["id"], title=pkg["title"] if rng.random() < 0.5 else pkg["title"].lower()))
        if "{title}" in t:
            gold["places"] = [p for p in pkg["places"] if DISPLAY.get(p, "").lower() in pkg["title"].lower()][:1]
    for d in deliver:
        if d not in ("compare", "open_trip"):
            ph = rng.choice(phrases[d])
            if ph:
                frags.append(ph)

    if search_like and "compare" not in deliver and "open_trip" not in deliver:
        if rng.random() < 0.85:
            k = rng.choices([1, 2, 3], weights=[0.75, 0.2, 0.05])[0]
            gold["places"] = pick_places(rng, test, k, set())
            frags.append(places_phrase(gold["places"], rng, test))
        if rng.random() < 0.25:
            gold["not_places"] = pick_places(rng, test, rng.choice([1, 1, 2]), set(gold["places"]))
            frags.append(not_places_phrase(gold["not_places"], rng, test))
    if search_like:
        if rng.random() < 0.55:
            gold["days"] = rng.choice([2, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 12, 14])
            frags.append(days_phrase(gold["days"], rng, test))
        if rng.random() < 0.55:
            adults = rng.choices([1, 2, 3, 4, 5, 6, 8], weights=[1, 6, 2, 3, 1, 1, 0.5])[0]
            children = rng.choices([0, 1, 2, 3], weights=[6, 2, 2, 0.4])[0] if adults >= 2 else 0
            gold["party"] = {"adults": adults, "children": children}
            frags.append(party_phrase(adults, children, rng, test))
        if rng.random() < 0.35:
            gold["budget_max"] = rng.choice([8000, 10000, 12000, 15000, 18000, 20000, 25000, 30000, 35000, 40000,
                                             45000, 50000, 60000, 75000, 80000, 100000, 120000, 150000, 200000, 250000])
            frags.append(budget_phrase(gold["budget_max"], rng, test))
        if rng.random() < 0.25:
            gold["tier"] = rng.choice([3, 4, 5])
            frags.append(tier_phrase(gold["tier"], rng, test))

    head = frags[:1] if deliver[0] in ("compare", "open_trip") else []
    body = frags[len(head):]
    rng.shuffle(body)
    frags = head + body
    if "list_trips" in deliver and len(frags) > 1 and rng.random() < 0.5:
        # put the "show trips" phrase last sometimes, like real chats
        frags = frags[1:] + frags[:1]
    sep = rng.choice([", ", " ", ", ", ". ", " - ", " "])
    msg = sep.join(f for f in frags if f)
    if rng.random() < 0.15 and deliver[0] not in ("smalltalk",):
        msg = rng.choice(GREETINGS) + rng.choice([" ", ", ", " - "]) + msg
    if rng.random() < 0.12:
        msg = msg + " " + rng.choice(FILLERS)
    protect = set(gold["places"]) | set(gold["not_places"])
    msg = add_noise(msg, rng, protect=protect, level=1.3 if test else 1.0)
    if not msg.strip():
        msg = "hi"

    history = []
    for _ in range(rng.choices([0, 1, 2, 3], weights=[4, 3, 2, 1])[0]):
        h = rng.choice([
            "hi", "need a beach trip", "looking for a holiday", "any offers?", "planning something for diwali",
            "my parents want a pilgrimage", "something in the mountains", "honeymoon trip", "office offsite",
            "thanks", "ok", "summer vacation plan", "kids ki chutti hai",
        ])
        history.append(add_noise(h, rng))
    ex = {"id": f"{'t' if test else 'a'}{idx:06d}", "job": "A", "history": history, "message": msg, "gold": gold}
    if test:
        ex["ood"] = is_ood(msg)
    return ex


# ----------------------------------------------------------------------------- Job B
def price_str(p: int) -> str:
    return f"₹{fmt_inr(p)}"


def min_price(rec: dict) -> tuple[int, str] | None:
    opts = [(p, s) for s, p in rec["tiers"].items() if p is not None]
    return min(opts) if opts else None


def gen_job_b(rng: random.Random, idx: int, split: str, catalog: list[dict]) -> dict:
    test = split == "test"
    published = [r for r in catalog if r["status"] == "published"]
    place = rng.choice(list({p for r in published for p in r["places"]}))
    same = [r for r in catalog if place in r["places"]]
    n = rng.randint(3, 8)
    recs = rng.sample(same, k=min(len(same), n))
    while len(recs) < n:
        r = rng.choice(catalog)
        if r not in recs:
            recs.append(r)
    rng.shuffle(recs)
    live = [r for r in recs if r["status"] == "published"]
    if not live:
        recs[0] = dict(recs[0], status="published")
        live = [recs[0]]
    disp = DISPLAY.get(place, place.title())
    qtype = rng.choices(
        ["tier_price", "cheapest", "days", "hotel", "compare", "budget", "unanswerable", "inclusion"],
        weights=[0.22, 0.14, 0.14, 0.1, 0.1, 0.12, 0.08, 0.1])[0]
    facts: list[tuple[str, str]] = []  # (record id, value string) the gold answer relies on
    target = rng.choice(live)
    tname = target["title"]

    def tier_sentence(r, star):
        p = r["tiers"].get(star)
        if p is None:
            facts.append((r["id"], "tbc"))
            return f"The {star}-star price of {r['title']} is not available yet, so the price is to be confirmed [{r['id']}]."
        facts.append((r["id"], str(p)))
        return f"The {star}-star option of {r['title']} costs {price_str(p)} per adult [{r['id']}]."

    if qtype == "tier_price":
        star = rng.choice(list(target["tiers"].keys()) + (["5"] if "5" not in target["tiers"] else []))
        q = rng.choice([f"How much is the {star} star option of {tname}?", f"{tname} {star} star ka price?",
                        f"what does {tname} cost in {star} star", f"{star}-star price for {tname} pls"]
                       + ([f"price of {star} star in {tname}??"] if test else []))
        if star not in target["tiers"]:
            ans = f"{tname} does not offer that star rating in these records [{target['id']}]."
            facts.append((target["id"], "no_tier"))
        else:
            ans = tier_sentence(target, star)
    elif qtype == "cheapest":
        q = rng.choice([f"cheapest {disp} trip?", f"Which is the cheapest {disp} package?", f"sabse sasta {disp} wala konsa hai",
                        f"lowest price option for {disp}"] + ([f"most budget friendly {disp} one?"] if test else []))
        cands = [(min_price(r), r) for r in live if place in r["places"] and min_price(r)]
        if not cands:
            ans = f"None of these packages for {disp} has a confirmed price yet, so I am unsure which is cheapest."
        else:
            (p, s), r = min(cands, key=lambda x: x[0][0])
            facts.append((r["id"], str(p)))
            ans = f"The cheapest option is {r['title']}: the {s}-star stay costs {price_str(p)} per adult [{r['id']}]."
    elif qtype == "days":
        want = rng.choice([3, 4, 5, 6, 7, 8, 10])
        q = rng.choice([f"Is there a {want} day trip to {disp}?", f"{want} days {disp} package hai kya?",
                        f"need {disp} for {want} days", f"any {want}-day {disp} plan?"]
                       + ([f"{disp} {want} din ka kuch hai?"] if test else []))
        match = [r for r in live if place in r["places"] and r["days"] == want]
        if match:
            r = match[0]
            facts.append((r["id"], str(r["days"])))
            ans = f"Yes, {r['title']} is a {r['days']}-day trip [{r['id']}]."
        else:
            near = [r for r in live if place in r["places"]] or live
            r = min(near, key=lambda r: abs(r["days"] - want))
            facts.append((r["id"], str(r["days"])))
            rel = "shorter" if r["days"] < want else "longer"
            ans = (f"No package here matches the number of days you asked for. The closest is {r['title']}, "
                   f"which is {r['days']} days, {rel} than you asked [{r['id']}].")
    elif qtype == "hotel":
        star = rng.choice(list(target["hotels"].keys()))
        q = rng.choice([f"Which hotel is in the {star} star option of {tname}?", f"{tname} me {star} star hotel konsa hai",
                        f"hotel name for {tname} {star}*"])
        facts.append((target["id"], target["hotels"][star]))
        ans = f"The {star}-star option of {tname} uses {target['hotels'][star]} [{target['id']}]."
    elif qtype == "compare":
        others = [r for r in live if r is not target]
        if not others:
            return gen_job_b(rng, idx, split, catalog)
        other = rng.choice(others)
        common = [s for s in ("3", "4", "5") if s in target["tiers"] and s in other["tiers"]]
        star = rng.choice(common) if common else "3"
        q = rng.choice([f"Compare {tname} and {other['title']} for {star} star", f"{tname} vs {other['title']}, {star} star?",
                        f"which is cheaper in {star} star: {tname} or {other['title']}"])
        parts = []
        for r in (target, other):
            if star in r["tiers"]:
                parts.append(tier_sentence(r, star))
            else:
                facts.append((r["id"], "no_tier"))
                parts.append(f"{r['title']} does not offer that star rating [{r['id']}].")
        parts.append(f"{target['title']} is {target['days']} days and {other['title']} is {other['days']} days [{target['id']}][{other['id']}].")
        ans = " ".join(parts)
    elif qtype == "budget":
        b = rng.choice([15000, 20000, 25000, 30000, 40000, 50000, 75000, 100000])
        q = rng.choice([f"Which trips are under {price_str(b)}?", f"{b//1000}k ke andar kya hai?",
                        f"anything within {fmt_inr(b)} per person?", f"budget {b//1000}k, options?"])
        fit = [(min_price(r), r) for r in live if min_price(r) and min_price(r)[0] <= b]
        if fit:
            fit.sort(key=lambda x: x[0][0])
            sents = []
            for (p, s), r in fit[:3]:
                facts.append((r["id"], str(p)))
                sents.append(f"{r['title']} starts at {price_str(p)} per adult for the {s}-star stay [{r['id']}].")
            ans = " ".join(sents)
        else:
            cands = [(min_price(r), r) for r in live if min_price(r)]
            if cands:
                (p, s), r = min(cands, key=lambda x: x[0][0])
                facts.append((r["id"], str(p)))
                ans = (f"No package here fits within your budget. The cheapest is {r['title']} at "
                       f"{price_str(p)} per adult for the {s}-star stay [{r['id']}].")
            else:
                ans = "No package here has a confirmed price, so I am unsure any fits your budget."
    elif qtype == "inclusion":
        inc = rng.choice(["breakfast", "airport transfers", "sightseeing", "flights", "all meals", "guide"])
        q = rng.choice([f"Does {tname} include {inc}?", f"{tname} me {inc} included hai?", f"is {inc} part of {tname}"])
        if inc in target["inclusions"]:
            ans = f"Yes, {tname} includes {inc} [{target['id']}]."
        else:
            ans = f"The record for {tname} does not list {inc}, so I am unsure; please check with our team [{target['id']}]."
        facts.append((target["id"], inc))
    else:  # unanswerable from the records
        q = rng.choice(["Is the hotel pet friendly?", "what is the cancellation policy?", "kya visa on arrival milta hai?",
                        "Is it safe to travel there in monsoon?", "can I pay in EMI?", "is there a pool?"])
        ans = "These package records do not answer that, so I am unsure. Please check with our team."

    show_drafts = rng.random() < 0.3  # at inference, code removes drafts; still teach robustness
    shown = recs if show_drafts else [r for r in recs if r["status"] == "published"]
    records = [_public(r) for r in shown]
    ex = {"id": f"{'u' if test else 'b'}{idx:06d}", "job": "B", "question": q, "records": records,
          "gold_answer": ans, "gold_facts": facts, "qtype": qtype}
    if test:
        ex["ood"] = is_ood(q)
    return ex


def _public(rec: dict) -> dict:
    """The record as the hidden set gives it (keys like the brief's example)."""
    return {k: v for k, v in rec.items()}


# ----------------------------------------------------------------------------- driver
def generate(split: str, n_a: int, n_b: int, seed: int, carry_history: bool = False) -> list[dict]:
    rng = random.Random(f"{split}-{seed}")
    catalog = build_catalog(split, seed=0)
    exs = [gen_job_a(rng, i, split, catalog, carry_history) for i in range(n_a)]
    exs += [gen_job_b(rng, i, split, catalog) for i in range(n_b)]
    rng.shuffle(exs)
    return exs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/jobs")
    ap.add_argument("--train-a", type=int, default=60000)
    ap.add_argument("--train-b", type=int, default=40000)
    ap.add_argument("--test-a", type=int, default=600)
    ap.add_argument("--test-b", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, na, nb in (("train", a.train_a, a.train_b), ("dev", 600, 400), ("test", a.test_a, a.test_b)):
        # dev uses the train catalogue/phrasings with another seed; test is fully held out
        exs = generate("test" if split == "test" else "train", na, nb, seed=a.seed + (1 if split == "dev" else 0))
        if split == "dev":
            exs = [dict(e, id="d" + e["id"][1:]) for e in exs]
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for e in exs:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print(split, len(exs))
    for split in ("train", "test"):
        with open(out / f"catalog_{split}.json", "w", encoding="utf-8") as f:
            json.dump(build_catalog(split, seed=0), f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
