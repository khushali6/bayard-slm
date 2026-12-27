"""Job A and Job B answering on top of the engine (our own generation loop)."""
from __future__ import annotations

import math

import torch

from ..chat import job_a_prompt, job_b_prompt, visible_records
from ..engine.engine import Engine
from .grammar import JobADecoder, safe_conf
from .places import candidates as place_candidates
from .verifier import UNSURE, enforce

EMPTY_JSON = {"deliver": ["question"], "places": [], "not_places": [], "days": None, "party": None,
              "budget_max": None, "tier": None}


class Answerer:
    def __init__(self, engine: Engine, tok, calibration: dict | None = None, max_new_b: int = 160,
                 copy_places: bool = True, copy_names: bool = True):
        self.engine, self.tok = engine, tok
        self.copy_places = copy_places  # Job A places only from the message (slm.infer.places)
        self.copy_names = copy_names    # Job B package titles and hotels copied from the records (see copy_name)
        self.dec = JobADecoder(tok)
        self.cal = calibration or {}
        self.max_new_b = max_new_b
        self.banned = torch.tensor(sorted(tok.special_ids - {tok.end}), dtype=torch.long)

    # ------------------------------------------------------------------ Job A
    def job_a(self, chat_id: str, history: list[str], message: str) -> tuple[dict, float]:
        prompt = job_a_prompt(self.tok, history, message)
        with self.engine.open(chat_id, prompt) as s:
            logits = s.prefill()
            s.mark_first_token()
            cands = place_candidates(message, history) if self.copy_places else None
            obj, conf, _ = self.dec.decode(s.feed, logits, cands)
        return obj, safe_conf(conf)

    # ------------------------------------------------------------------ Job B
    def greedy(self, s, logits: torch.Tensor, max_new: int, names: dict | None = None) -> tuple[list[int], float]:
        """Greedy decoding. With ``names`` (from ``name_seqs``), package titles and hotel names are copied from the
        records: when the model starts one, or has just written "uses" / "option of" / "record for" ..., the next
        tokens are chosen only among the records' names (the model's own probabilities pick which one)."""
        out: list[int] = []
        lp_sum, n_lp = 0.0, 0
        while len(out) < max_new:
            lg = logits.float().clone()
            lg[self.banned.to(lg.device)] = float("-inf")
            logp = torch.log_softmax(lg, -1)
            t = int(torch.argmax(lg))
            s.mark_first_token()
            if t == self.tok.end:
                break
            if names:
                seqs = self._name_options(out, t, names)
                if seqs:
                    # copied name tokens do not count towards the confidence (as forced tokens in Job A): an
                    # unfamiliar package name would otherwise make every answer look unsure
                    logits, _ = self.copy_name(s, logits, seqs, out)
                    if _looping(out):
                        break
                    continue
            lp_sum, n_lp = lp_sum + float(logp[t]), n_lp + 1
            out.append(t)
            if _looping(out):
                break
            logits = s.feed([t])
        return out, math.exp(lp_sum / max(1, n_lp))

    # ------------------------------------------------------------------ copying names in Job B
    TITLE_AFTER = ("option of", "record for", "option is", "closest is", "cheapest is", "Yes,")
    HOTEL_AFTER = ("uses", "stay at", "stays at")

    def name_seqs(self, records: list[dict]) -> dict:
        """Token sequences of the visible records' titles and hotels, as they appear after a space."""
        titles = {str(r["title"]) for r in visible_records(records) if r.get("title")}
        hotels = {str(h) for r in visible_records(records) for h in (r.get("hotels") or {}).values() if h}
        enc = self.tok.encode_text
        return {"title": [enc(" " + n) for n in sorted(titles)], "hotel": [enc(" " + n) for n in sorted(hotels)],
                "title0": [enc(n) for n in sorted(titles)]}

    def _name_options(self, out: list[int], t: int, names: dict) -> list[list[int]]:
        tail = self.tok.decode(out[-6:]).rstrip() if out else ""
        if any(tail.endswith(w) for w in self.HOTEL_AFTER):
            return names["hotel"]
        if any(tail.endswith(w) for w in self.TITLE_AFTER):
            return names["title"]
        pool = names["title0"] if not out else names["title"] + names["hotel"]
        return [q for q in pool if q and q[0] == t]  # the model is starting a name: finish it from the records

    def copy_name(self, s, logits: torch.Tensor, seqs: list[list[int]], out: list[int]) -> tuple[torch.Tensor, float]:
        """Walk the trie of ``seqs``. Where one name ends and a longer one goes on ("Kovalam Rendezvous" vs
        "Kovalam Rendezvous 11N 12D"), stop unless the model's own best token continues the longer one."""
        depth, alive, lp = 0, [q for q in seqs if q], 0.0
        while True:
            cont = [q for q in alive if len(q) > depth]
            if not cont:
                return logits, lp
            nxt = sorted({q[depth] for q in cont})
            lg = logits.float().clone()
            lg[self.banned.to(lg.device)] = float("-inf")
            logp = torch.log_softmax(lg, -1)
            if any(len(q) == depth for q in alive):
                t = int(torch.argmax(lg))
                if t not in nxt:
                    return logits, lp
            else:
                t = nxt[int(torch.argmax(lg[torch.tensor(nxt)]))]
            lp += float(logp[t])
            out.append(t)
            logits = s.feed([t])
            alive = [q for q in cont if q[depth] == t]
            depth += 1

    def job_b(self, chat_id: str, question: str, records: list[dict]) -> tuple[str, float, str]:
        if not visible_records(records):  # nothing published to answer from: say so, without the model
            return UNSURE, 1.0, ""
        prompt = job_b_prompt(self.tok, question, records)
        with self.engine.open(chat_id, prompt) as s:
            logits = s.prefill()
            ids, conf = self.greedy(s, logits, self.max_new_b, self.name_seqs(records) if self.copy_names else None)
        raw = self.tok.decode(ids).strip()
        answer, _ = enforce(raw, records)
        tau = self.cal.get("job_b_unsure_below")
        if tau is not None and conf < tau and answer != UNSURE:
            answer = UNSURE
        return answer, conf, raw


def _looping(ids: list[int], n: int = 8) -> bool:
    """Stop a degenerate repetition (the same n-gram three times in a row)."""
    if len(ids) < 3 * n:
        return False
    a = ids[-n:]
    return ids[-2 * n:-n] == a and ids[-3 * n:-2 * n] == a
