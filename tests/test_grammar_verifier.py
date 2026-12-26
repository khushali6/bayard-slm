import json

import torch

from slm.eval.evaluate import valid_json
from slm.infer.grammar import JobADecoder
from slm.infer.verifier import UNSURE, audit, enforce


def _oracle(dec, target, vocab):
    pos = [0]

    def feed(ids):
        for t in ids:
            assert t == target[pos[0]]
            pos[0] += 1
        lg = torch.full((vocab,), -5.0)
        if pos[0] < len(target):
            lg[target[pos[0]]] = 5.0
        return lg

    lg = torch.full((vocab,), -5.0)
    lg[target[0]] = 5.0
    return feed, lg


def test_grammar_reproduces_training_targets_exactly(tok, jobs):
    dec = JobADecoder(tok)
    n = 0
    for line in open(jobs / "train.jsonl", encoding="utf-8"):
        e = json.loads(line)
        if e["job"] != "A":
            continue
        target = dec.encode_target(e["gold"])
        feed, lg = _oracle(dec, target, tok.vocab_size)
        obj, conf, emitted = dec.decode(feed, lg)
        assert obj == e["gold"] and emitted == target
        assert json.loads(tok.decode(emitted)) == e["gold"]
        n += 1
        if n >= 300:
            break


def test_grammar_always_valid_json_even_with_random_logits(tok):
    dec = JobADecoder(tok)
    for seed in range(60):
        g = torch.Generator().manual_seed(seed)
        emitted = []

        def feed(ids):
            emitted.extend(ids)
            return torch.randn(tok.vocab_size, generator=g) * 5

        obj, conf, em = dec.decode(feed, torch.randn(tok.vocab_size, generator=g) * 5)
        assert valid_json(obj), obj
        text = json.loads(tok.decode(em))  # the emitted text itself parses, to the same object
        assert {k: ([x.strip() for x in v] if k.endswith("places") else v) for k, v in text.items()} == obj


RECS = [
    {"id": "p_0142", "title": "Goa Escape 5N 6D", "status": "published", "days": 6,
     "tiers": {"3": 31000, "4": 38500, "5": None}, "hotels": {"4": "Palm Grand Goa"}},
    {"id": "p_0007", "title": "Goa Secret Deal", "status": "draft", "days": 6, "tiers": {"3": 1000}},
]


def test_verifier_keeps_grounded_sentences():
    a = "The 4-star option of Goa Escape 5N 6D costs ₹38,500 per adult [p_0142]."
    assert enforce(a, RECS)[0] == a
    assert audit(a, RECS) == {"unsupported": False, "citations": 1, "true_citations": 1, "draft_shown": False,
                              "unsure": False}


def test_verifier_removes_made_up_numbers_names_and_drafts():
    a = ("The 4-star option costs ₹35,000 per adult [p_0142]. It stays at Palm Grand Goa [p_0142]. "
         "It is near Sunset Beach Resort [p_0142]. Goa Secret Deal costs ₹1,000 [p_0007].")
    out, checks = enforce(a, RECS)
    assert out == "It stays at Palm Grand Goa [p_0142]."
    assert audit(a, RECS)["draft_shown"] and audit(out, RECS)["draft_shown"] is False


def test_verifier_says_unsure_when_nothing_survives():
    assert enforce("It costs ₹99 [p_9999].", RECS)[0] == UNSURE
    assert enforce("Prices start at ₹20,000.", RECS)[0] == UNSURE  # a number with no citation


def test_all_gold_answers_pass_the_verifier(jobs):
    for split in ("train", "test"):
        for line in open(jobs / f"{split}.jsonl", encoding="utf-8"):
            e = json.loads(line)
            if e["job"] == "B":
                assert enforce(e["gold_answer"], e["records"])[0] == e["gold_answer"], e["gold_answer"]


def test_calibration_answers_only_when_more_likely_right_than_wrong(monkeypatch):
    import slm.eval.evaluate as ev

    gold = [{"id": f"b{i}", "job": "B"} for i in range(40)]
    # confidence i/40; low-confidence answers are mostly wrong, high-confidence ones mostly right
    preds = {f"b{i}": {"conf": i / 40, "answer": "ok" if (i >= 20 or i % 4 == 0) else "bad"} for i in range(40)}
    monkeypatch.setattr(ev, "b_correct", lambda ans, g: ans == "ok")
    c = ev.calibrate(preds, gold, band=10)
    assert abs(c["job_b_unsure_below"] - 0.5) < 1e-9   # bands 0-9, 10-19 are 30% right; 20-29, 30-39 100%
    assert c["dev_coverage"] == 0.5 and c["dev_precision_answered"] == 1.0
    # answers the checker already made "unsure" do not move the threshold
    preds["b39"]["answer"] = "I am unsure: ..."
    assert ev.calibrate(preds, gold, band=10)["n_kept_by_checker"] == 39


def test_place_candidates_copy_or_close_known_name():
    from slm.infer.places import candidates, damerau

    assert damerau("switzerland", "switezrland", 2) == 1  # transposition counts once
    c = candidates("under 30k - trip to ladakh - switezrland nahi", ["7 din ka plan"])
    assert "switzerland" in c and "ladakh" in c  # known names, one with a typo
    assert "nahi" not in c  # chat words are never places
    assert "zanzibar" in candidates("zanzibar side kuch hai?")  # exact words are allowed (unknown places)
    assert candidates("compare havelock and chopta 3 adults pls") == ["havelock", "chopta"]  # not "havelock and"
    assert "thekkady skip" not in candidates("Kasol, Thekkady skip shillong")  # no run-on past a known place
    assert candidates("dallhousie pkg 60k max hai") == ["dalhousie"]  # a typo of a known place is not a new place
    assert "ho chi minh city" in candidates("ho chi minh city side pls")  # up to 4 words
    assert candidates("trip to osaka aur orchha, 3 pax") == ["orchha", "osaka"]  # no "pax", no "osaka aur orchha"
    assert "munnar" not in c and "goa" not in c  # nothing that is not in the customer's words
    assert not any(ch.isdigit() for s in c for ch in s)


def test_citation_repair_and_typed_checks():
    from slm.infer.verifier import enforce

    recs = [{"id": "p_0101", "title": "Munnar Escape", "status": "published", "days": 4,
             "tiers": {"3": 30000, "4": 38000, "5": 44500}, "hotels": {"4": "River Grand Munnar"}},
            {"id": "p_0301", "title": "Ooty Bliss 3N 4D", "status": "published", "days": 4,
             "tiers": {"3": 21000, "4": 26000, "5": 44500}, "hotels": {"4": "Hill Retreat Ooty"}},
            {"id": "p_0116", "title": "Alibaug Weekender", "status": "published", "days": 3, "tiers": {"3": 8000}},
            {"id": "p_0165", "title": "Mahabaleshwar & Alibaug Weekender", "status": "published", "days": 6,
             "tiers": {"3": 13500}}]
    # right fact, wrong id -> re-cited to the one record that holds it
    assert enforce("The 5-star option of Munnar Escape costs ₹44,500 per adult [p_0301].", recs)[0] == \
        "The 5-star option of Munnar Escape costs ₹44,500 per adult [p_0101]."
    # a comparison: each clause is re-cited to the package it names
    out = enforce("Munnar Escape is 4 days and Alibaug Weekender is 3 days [p_0301][p_0301].", recs)[0]
    assert out == "Munnar Escape is 4 days and Alibaug Weekender is 3 days [p_0101][p_0116]."
    # typed facts: a number that is in the record, but in the wrong field, is not a fact
    assert "unsure" in enforce("Munnar Escape is a 3-day trip [p_0101].", recs)[0]           # 3 is only a star
    assert "unsure" in enforce("The 4-star option of Munnar Escape costs ₹30,000 per adult [p_0101].", recs)[0]
    assert "unsure" in enforce("The 4-star option of Munnar Escape uses Hill Retreat Ooty [p_0101].", recs)[0]
    # another package's price, even with a citation to that package, is not repaired into this one
    assert "unsure" in enforce("The 3-star option of Alibaug Weekender costs ₹13,500 per adult [p_0165].", recs)[0]
    # with repair off, a wrong id is simply deleted (the old behaviour)
    assert "unsure" in enforce("The 5-star option of Munnar Escape costs ₹44,500 per adult [p_0301].", recs,
                               repair=False)[0]


def test_grammar_ends_even_if_the_model_repeats_itself(tok):
    """A model stuck on one output (same logits every step) must still produce valid JSON within the length bound.
    Before the fix, a repeated place name did not count towards the list cap, so this looped without end."""
    import json

    import torch

    from slm.engine.loadtest import JOB_A_MAX_REPLY
    from slm.infer.grammar import JobADecoder

    dec = JobADecoder(tok)
    for seed in range(20):
        g = torch.Generator().manual_seed(seed)
        stuck = torch.randn(tok.vocab_size, generator=g) * 5
        fed: list[int] = []

        def feed(ids, stuck=stuck, fed=fed):
            fed.extend(ids)
            assert len(fed) <= JOB_A_MAX_REPLY, "decoder did not stop"
            return stuck.clone()

        obj, _, emitted = dec.decode(feed, stuck.clone())
        json.loads(json.dumps(obj))
        assert emitted == fed and len(emitted) <= JOB_A_MAX_REPLY


def test_job_b_copies_names_from_the_records(tok):
    """A model that prefers a made-up word after "option of" still writes a record's title."""
    import torch

    from slm.infer.decode import Answerer

    recs = [{"id": "p_5001", "title": "Kovalam Rendezvous", "status": "published", "days": 4, "tiers": {"3": 9000},
             "hotels": {"3": "Cedar Camp Kovalam"}},
            {"id": "p_5002", "title": "Kovalam Rendezvous 11N 12D", "status": "published", "days": 12, "tiers": {"3": 9000}},
            {"id": "p_5003", "title": "Secret Deal", "status": "draft", "days": 4, "tiers": {"3": 1}}]

    class FakeEngine:
        pass

    ans = Answerer(FakeEngine(), tok)
    names = ans.name_seqs(recs)
    assert tok.encode_text(" Secret Deal") not in names["title"]  # drafts are never offered
    prefix = tok.encode_text("The 3-star option of")
    fed = list(prefix)

    class S:
        def mark_first_token(self):
            pass

        def feed(self, ids):
            fed.extend(ids)
            lg = torch.zeros(tok.vocab_size)
            lg[tok.encode_text(" Magic")[0]] = 5.0  # the model "wants" an invented word
            if len(fed) > len(prefix) + 12:
                lg[tok.end] = 10.0
            return lg

    out = list(prefix)
    s = S()
    logits, _ = ans.copy_name(s, s.feed([]), ans._name_options(out, 0, names), out)
    text = tok.decode(out[len(prefix):])
    assert text.strip() in {"Kovalam Rendezvous", "Kovalam Rendezvous 11N 12D"}, text
