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
