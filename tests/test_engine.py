"""Part 4: answers never change with swapping, restart survival, checksum and model-id checks."""
import json
import random
from pathlib import Path

import pytest
import torch

from slm.config import get_config
from slm.engine.engine import FAST, Engine, EngineConfig
from slm.engine.rom import RomStore
from slm.model import SLM

SYS = list(range(10, 47))  # 37 tokens: 2 shared blocks + a 5-token tail


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return SLM(get_config("tiny", vocab_size=300)).eval()


def drive(eng, n_msgs=50, n_chats=10, seed=1, convs=None, start=0):
    rng = random.Random(seed)
    convs = convs if convs is not None else {f"c{i}": list(SYS) for i in range(n_chats)}
    outs = []
    for step in range(n_msgs):
        rng2 = random.Random(seed * 1000 + start + step)
        cid = f"c{rng2.randrange(n_chats)}"
        prev = len(convs[cid])
        convs[cid] += [rng2.randrange(50, 300) for _ in range(rng2.randint(3, 30))]
        s = eng.open(cid, convs[cid], prev_len=prev)
        lg = s.prefill()
        gen = []
        for _ in range(6):
            t = int(lg.argmax())
            gen.append(t)
            lg = s.feed([t])
        s.close()
        convs[cid] += gen
        outs.append(gen)
    return outs, convs


def make(model, tmp, **kw):
    cfg = dict(fast_blocks=4000, ram_blocks=4000, rom_blocks=0, rom_dir=str(tmp))
    cfg.update(kw)
    return Engine(model, EngineConfig(**cfg), SYS)


def test_same_answers_with_and_without_swapping(model, tmp_path):
    ref, _ = drive(make(model, tmp_path / "a"))
    configs = [dict(fast_blocks=20, ram_blocks=8, rom_blocks=1 << 20),   # ours: all three tiers
               dict(fast_blocks=20, ram_blocks=8, rom_blocks=0),         # setup B: dropped + recomputed
               dict(keep_cache=False),                                   # setup A: nothing kept
               dict(fast_blocks=20, ram_blocks=8, rom_blocks=30),        # ROM full -> drops
               dict(fast_blocks=20, ram_blocks=8, rom_blocks=1 << 20, crossover_tokens=10 ** 6)]  # always recompute
    for i, c in enumerate(configs):
        eng = make(model, tmp_path / f"r{i}", **c)
        out, _ = drive(eng)
        eng.flush()
        rep = eng.report()
        eng.shutdown()
        assert out == ref, (c, rep["moves"])
    assert rep["moves"].get("fast->ram", 0) > 0


def test_tiers_are_actually_used_and_caps_hold(model, tmp_path):
    eng = make(model, tmp_path, fast_blocks=20, ram_blocks=8, rom_blocks=1 << 20, rom_write_queue=2)
    drive(eng)
    eng.flush()
    r = eng.report()
    assert 0 < r["rom_max_write_queue"] <= 2  # blocks waiting for the disk are capped too (memory stays bounded)
    assert all(b.pending is None for ch in eng.chats.values() for b in ch.blocks if b.rom_version == b.version)
    for k in ("fast->ram", "ram->rom", "rom->fast", "ram->fast"):
        assert r["moves"].get(k, 0) > 0, r["moves"]
    u = eng.usage()
    assert u["ram_used"] <= u["ram_cap"] and u["fast_used"] <= u["fast_cap"]
    # shared system blocks: stored once, pinned in fast memory, the same slots for every chat
    slots = {tuple(b.slot for b in ch.blocks if b.shared) for ch in eng.chats.values()}
    assert len(slots) == 1 and all(b.tier == FAST for b in eng.shared)
    eng.shutdown()


def test_restart_loads_quiet_chats_from_rom_and_answers_match(model, tmp_path):
    ref, convs_ref = drive(make(model, tmp_path / "ref"), n_msgs=60)
    rom = tmp_path / "rom"
    e1 = make(model, rom, fast_blocks=20, ram_blocks=8, rom_blocks=1 << 20)
    out1, convs = drive(e1, n_msgs=30)
    e1.flush()
    on_disk = len(list((rom / "blocks").rglob("*.kv")))
    del e1  # "crash": no shutdown, in-memory tiers are lost
    e2 = make(model, rom, fast_blocks=20, ram_blocks=8, rom_blocks=1 << 20)
    assert e2.stats.events["recovered_blocks"] == on_disk > 0
    out2, _ = drive(e2, n_msgs=30, convs=convs, start=30)
    assert out1 + out2 == ref
    assert e2.stats.moves.get("rom->fast", 0) > 0
    e2.shutdown()


def test_damaged_block_is_caught_and_recomputed(model, tmp_path):
    ref, _ = drive(make(model, tmp_path / "ref"), n_msgs=60)
    rom = tmp_path / "rom"
    e1 = make(model, rom, fast_blocks=20, ram_blocks=8, rom_blocks=1 << 20)
    out1, convs = drive(e1, n_msgs=30)
    e1.flush()
    files = sorted((rom / "blocks").rglob("*.kv"))
    for f in files[:: max(1, len(files) // 5)]:  # damage a few blocks by hand
        b = bytearray(f.read_bytes())
        b[-40] ^= 0xFF
        f.write_bytes(bytes(b))
    e2 = make(model, rom, fast_blocks=20, ram_blocks=8, rom_blocks=1 << 20)
    out2, _ = drive(e2, n_msgs=30, convs=convs, start=30)
    assert out1 + out2 == ref
    assert e2.stats.events.get("rom_rejected: checksum mismatch", 0) > 0
    assert e2.stats.moves.get("recomputed", 0) > 0
    e2.shutdown()


def test_block_from_another_model_is_never_used(model, tmp_path):
    rom = tmp_path / "rom"
    e1 = make(model, rom, fast_blocks=20, ram_blocks=8, rom_blocks=1 << 20)
    drive(e1, n_msgs=30)
    e1.flush()
    torch.manual_seed(1)
    other = SLM(get_config("tiny", vocab_size=300)).eval()
    e2 = make(other, rom, fast_blocks=20, ram_blocks=8, rom_blocks=1 << 20)
    assert e2.stats.events["recovered_blocks"] == 0
    assert e2.stats.events["recovery_rejected_files"] > 0
    e2.shutdown()


def test_rom_store_rejects_wrong_model_and_bad_bytes(tmp_path):
    from slm.engine.rom import CorruptBlock, RomHeader

    s = RomStore(tmp_path, "model-a")
    t = torch.randn(2, 2, 2, 16, 4)
    s.write_sync(RomHeader("model-a", "chat", 3, [1, 2, 3], "h", "float32", list(t.shape)), t)
    _, back = s.read("chat", 3, expect_chain="h")
    assert torch.equal(back, t)
    with pytest.raises(CorruptBlock):
        s.read("chat", 3, expect_chain="other")
    s2 = RomStore(tmp_path, "model-b")
    with pytest.raises(CorruptBlock):
        s2.read("chat", 3)
    p = s.path("chat", 3)
    b = bytearray(p.read_bytes())
    b[50] ^= 1
    p.write_bytes(bytes(b))
    with pytest.raises(CorruptBlock):
        s.read("chat", 3)
    s.close()
    s2.close()
    assert Path(p).exists()


def test_crash_test_kill9_restart_and_damaged_block(tok, jobs, tmp_path):
    """Part 5 step 4 + demo step 6, as one run: kill -9 halfway, damage one ROM block by hand, restart."""
    from slm.engine.crashtest import main as crashtest

    out = tmp_path / "crash"
    crashtest(["--out", str(out), "--corrupt-one", "--random", "tiny", "--tokenizer", tok.path,
               "--test", str(jobs / "test.jsonl"), "--chats", "40", "--device", "cpu", "--print-every", "100000"])
    r = json.loads((out / "crash_test.json").read_text())
    assert 0 < r["done_before_kill"] < r["messages"]
    assert r["identical_replies"] == r["messages"] and r["token_mismatch_rate"] == 0
    assert r["recovered_blocks_from_rom"] > 0
    assert r["damaged_block"] and r["rom_rejected_after_restart"].get("rom_rejected: checksum mismatch") == 1


def test_load_test_budgets_the_longest_job_a_reply(tok):
    """A Job A reply is a whole JSON object; the load test must budget its worst case, or a chat outgrows the context."""
    from slm.engine.loadtest import JOB_A_MAX_REPLY
    from slm.infer.grammar import MAX_DIGITS, MAX_PLACES, MAX_STR_TOKENS, segments_text

    big = 10 ** (MAX_DIGITS - 1)
    g = {"deliver": ["list_trips", "open_trip", "compare", "cheapest"], "places": ["a"] * MAX_PLACES,
         "not_places": ["a"] * MAX_PLACES, "days": big, "party": {"adults": big, "children": big},
         "budget_max": big, "tier": 5}
    bound = len(tok.encode_text(segments_text(g))) + 2 * MAX_PLACES * (MAX_STR_TOKENS - 1) + 1  # + end token
    assert JOB_A_MAX_REPLY >= bound
