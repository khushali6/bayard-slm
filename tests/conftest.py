"""Shared fixtures. Everything runs on CPU, offline, with a tiny random-weight model and a
small tokenizer trained on the fly from script-generated data."""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.set_num_threads(1)  # tiny tensors: one thread is faster and keeps the suite well under 5 minutes

from slm.chat import SYSTEM  # noqa: E402
from slm.config import get_config  # noqa: E402
from slm.data.catalog import render_record  # noqa: E402
from slm.data.synth_jobs import generate  # noqa: E402
from slm.infer.grammar import segments_text  # noqa: E402
from slm.model import SLM  # noqa: E402
from slm.tok.tokenizer import Tok, train_tokenizer  # noqa: E402


@pytest.fixture(scope="session")
def jobs(tmp_path_factory):
    d = tmp_path_factory.mktemp("jobs")
    for split, kind, na, nb, seed in (("train", "train", 1500, 800, 0), ("test", "test", 120, 80, 0)):
        with open(d / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for e in generate(kind, na, nb, seed):
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    return d


@pytest.fixture(scope="session")
def tok(jobs, tmp_path_factory):
    exs = [json.loads(line) for line in open(jobs / "train.jsonl", encoding="utf-8")]

    def texts():
        yield SYSTEM
        for e in exs:
            if e["job"] == "A":
                yield e["message"]
                yield segments_text(e["gold"])
            else:
                yield e["question"]
                yield e["gold_answer"]
                yield "\n".join(render_record(r) for r in e["records"])

    p = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    train_tokenizer(texts(), 1200, p)
    return Tok(p)


@pytest.fixture(scope="session")
def tiny_model(tok):
    torch.manual_seed(0)
    return SLM(get_config("tiny", vocab_size=tok.vocab_size)).eval()
