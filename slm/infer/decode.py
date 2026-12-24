"""Job A and Job B answering on top of the engine (our own generation loop)."""
from __future__ import annotations

import math

import torch

from ..chat import job_a_prompt, job_b_prompt
from ..engine.engine import Engine
from .grammar import JobADecoder, safe_conf
from .places import candidates as place_candidates
from .verifier import UNSURE, enforce

EMPTY_JSON = {"deliver": ["question"], "places": [], "not_places": [], "days": None, "party": None,
              "budget_max": None, "tier": None}


class Answerer:
    def __init__(self, engine: Engine, tok, calibration: dict | None = None, max_new_b: int = 160,
                 copy_places: bool = True):
        self.engine, self.tok = engine, tok
        self.copy_places = copy_places  # Job A places only from the message (slm.infer.places)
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
    def greedy(self, s, logits: torch.Tensor, max_new: int) -> tuple[list[int], float]:
        out: list[int] = []
        lp = 0.0
        for _ in range(max_new):
            lg = logits.float().clone()
            lg[self.banned.to(lg.device)] = float("-inf")
            logp = torch.log_softmax(lg, -1)
            t = int(torch.argmax(lg))
            s.mark_first_token()
            if t == self.tok.end:
                break
            lp += float(logp[t])
            out.append(t)
            if _looping(out):
                break
            logits = s.feed([t])
        n = max(1, len(out))
        return out, math.exp(lp / n)

    def job_b(self, chat_id: str, question: str, records: list[dict]) -> tuple[str, float, str]:
        prompt = job_b_prompt(self.tok, question, records)
        with self.engine.open(chat_id, prompt) as s:
            logits = s.prefill()
            ids, conf = self.greedy(s, logits, self.max_new_b)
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
