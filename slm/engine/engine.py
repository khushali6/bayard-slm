"""Inference engine with a paged KV cache that moves itself between three tiers.

    fast memory  (GPU, or a capped pool on CPU)  - shared system blocks (pinned) + chats generating now
    RAM          (hard cap, in blocks)            - chats waiting for their next message
    ROM          (hard cap, files on SSD)         - quiet chats; survives restarts

* The KV cache is stored in blocks of 16 tokens; each chat keeps a list of blocks.
* The system prompt's full blocks are computed once, pinned in fast memory and shared by all chats.
* When fast memory is full, blocks of the least-recently-used idle chats move to RAM; when RAM is
  full they move to ROM (written by a background thread); when ROM is full they are dropped.
* When a chat sends its next message, its blocks come back to fast memory before prefill: copied
  from RAM, read from ROM (checksum + model id + token chain verified) or recomputed from the
  tokens if the block is missing, damaged, from another model, or if recomputing is faster
  (chats shorter than the measured crossover).
* The client sends the full conversation each time (like any chat backend that owns the
  transcript); the engine reuses the longest cached prefix. That makes restarts trivial: after
  a crash the engine re-indexes ROM and every chat continues from whatever survived.

All decisions are automatic; the caller only opens a session, feeds tokens and closes it.
"""
from __future__ import annotations

import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import torch

from ..model import SLM, model_fingerprint
from .rom import CorruptBlock, RomHeader, RomStore, chain_hash

FAST, RAM, ROM, NONE = "fast", "ram", "rom", "none"
B = 16  # tokens per block


@dataclass
class EngineConfig:
    fast_blocks: int = 4096            # capacity of fast memory, in blocks (shared blocks included)
    ram_blocks: int = 16384            # hard cap of the RAM tier, in blocks
    rom_blocks: int = 1 << 20          # hard cap of the ROM tier, in blocks; 0 = no ROM tier
    rom_dir: str = "rom_cache"
    device: str = "cpu"
    dtype: str = "float32"
    keep_cache: bool = True            # False = setup A: nothing is kept between messages
    crossover_tokens: int | None = None  # recompute instead of reading ROM for chats shorter than this
    prefetch_threads: int = 1
    rom_write_queue: int = 64          # blocks waiting for the disk at most (then the engine waits): bounds memory


class Block:
    __slots__ = ("chat", "index", "tokens", "chain", "tier", "slot", "ram", "version", "rom_version",
                 "shared", "pending")

    def __init__(self, chat: str, index: int, tokens: list[int], chain: str, shared: bool = False):
        self.chat, self.index, self.tokens, self.chain, self.shared = chat, index, tokens, chain, shared
        self.tier = NONE
        self.slot: int | None = None
        self.ram: torch.Tensor | None = None
        self.pending: torch.Tensor | None = None  # copy being written to ROM
        self.version = 0
        self.rom_version: int | None = None  # version of the content in the ROM file, if any


@dataclass
class Chat:
    id: str
    blocks: list[Block]
    active: bool = False
    last_used: int = 0

    @property
    def n_tokens(self) -> int:
        return sum(len(b.tokens) for b in self.blocks)

    def tokens(self) -> list[int]:
        return [t for b in self.blocks for t in b.tokens]


@dataclass
class Stats:
    moves: Counter = field(default_factory=Counter)
    hits: Counter = field(default_factory=Counter)
    events: Counter = field(default_factory=Counter)
    recomputed_tokens: int = 0
    prefill_tokens: int = 0

    def as_dict(self, rom: RomStore | None) -> dict:
        tot = sum(self.hits.values()) or 1
        return {
            "moves": dict(self.moves),
            "hits": dict(self.hits),
            "hit_rate": {k: v / tot for k, v in self.hits.items()},
            "events": dict(self.events),
            "recomputed_tokens": self.recomputed_tokens,
            "prefill_tokens": self.prefill_tokens,
            "rom_bytes_written": rom.bytes_written if rom else 0,
            "rom_bytes_read": rom.bytes_read if rom else 0,
            "rom_writes": rom.writes if rom else 0,
            "rom_reads": rom.reads if rom else 0,
            "rom_max_write_queue": rom.max_queue if rom else 0,
        }


class Engine:
    def __init__(self, model: SLM, cfg: EngineConfig, system_tokens: list[int], log=None):
        self.model = model.eval()
        self.cfg = cfg
        self.dev = torch.device(cfg.device)
        self.dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[cfg.dtype]
        c = model.cfg
        self.block_shape = (c.n_layers, 2, c.n_kv_heads, B, c.head_dim)
        self.block_bytes = torch.Size(self.block_shape).numel() * torch.tensor([], dtype=self.dtype).element_size()
        self.pool = torch.zeros((cfg.fast_blocks, *self.block_shape), dtype=self.dtype, device=self.dev)
        self.free_slots = list(range(cfg.fast_blocks - 1, -1, -1))
        self.ram_count = 0
        self.rom_files: set[tuple[str, int]] = set()
        self.chats: dict[str, Chat] = {}
        self.lock = threading.RLock()
        self.clock = 0
        self.stats = Stats()
        self.log = log or (lambda *a: None)
        self.model_id = model_fingerprint(model)
        self.rom = RomStore(cfg.rom_dir, self.model_id, max_queue=cfg.rom_write_queue) if cfg.rom_blocks > 0 else None
        # finished ROM writes, posted by the writer thread and applied under self.lock by the engine
        # (the writer never takes the lock, so a full write queue can block the engine without deadlock)
        self._rom_done: deque = deque()
        self.prefetcher = ThreadPoolExecutor(cfg.prefetch_threads) if self.rom else None
        self._init_shared(system_tokens)
        if self.rom:
            self._recover()

    # ================================================================== setup
    def _init_shared(self, sys_tokens: list[int]):
        self.sys_tokens = list(sys_tokens)
        t = torch.tensor(self.sys_tokens, device=self.dev)
        _, k, v = self.model.forward_cached(t, 0, None, None)
        kv = torch.stack([k, v], dim=1).to(self.dtype)  # [L, 2, Hkv, T, hd]
        n_full = len(sys_tokens) // B
        self.shared: list[Block] = []
        chain = ""
        for i in range(n_full):
            toks = self.sys_tokens[i * B:(i + 1) * B]
            chain = chain_hash(chain, toks)
            blk = Block("__shared__", i, toks, chain, shared=True)
            blk.slot = self._take_slot_or_fail()
            self.pool[blk.slot].copy_(kv[:, :, :, i * B:(i + 1) * B])
            blk.tier = FAST
            self.shared.append(blk)
        self.shared_chain = chain
        self.tail_tokens = self.sys_tokens[n_full * B:]
        self.tail_kv = kv[:, :, :, n_full * B:].clone()

    def _take_slot_or_fail(self) -> int:
        if not self.free_slots:
            raise RuntimeError("fast memory too small for the shared system prompt")
        return self.free_slots.pop()

    def _new_chat(self, cid: str) -> Chat:
        chat = Chat(cid, list(self.shared))
        if self.tail_tokens:
            blk = Block(cid, len(self.shared), list(self.tail_tokens), chain_hash(self.shared_chain, self.tail_tokens))
            blk.slot = self._alloc_slot()
            self.pool[blk.slot].zero_()
            self.pool[blk.slot][:, :, :, :len(self.tail_tokens)].copy_(self.tail_kv)
            blk.tier = FAST
            chat.blocks.append(blk)
        self.chats[cid] = chat
        return chat

    def _recover(self):
        """After a restart: rebuild every chat's block list from the ROM headers."""
        found = self.rom.scan()
        n_ok = n_bad = 0
        for _, files in found.items():
            chain, idx, blocks, cid = self.shared_chain, len(self.shared), [], None
            while idx in files:
                try:
                    h = self.rom.read_header(files[idx])
                    ok = (h.model == self.model_id and h.index == idx and chain_hash(chain, h.tokens) == h.chain)
                except Exception:
                    ok = False
                if not ok:
                    n_bad += 1
                    break
                cid = h.chat
                blk = Block(cid, idx, list(h.tokens), h.chain)
                blk.tier, blk.rom_version = ROM, 0
                blocks.append(blk)
                self.rom_files.add((cid, idx))
                chain, idx = h.chain, idx + 1
            for i, p in files.items():  # files after a gap or a bad header are useless
                if i >= idx:
                    p.unlink(missing_ok=True)
            if cid is not None and blocks:
                self.chats[cid] = Chat(cid, list(self.shared) + blocks)
                n_ok += len(blocks)
        self.stats.events["recovered_blocks"] += n_ok
        self.stats.events["recovery_rejected_files"] += n_bad
        self.log(f"[engine] recovered {n_ok} blocks of {len(self.chats)} chats from ROM ({n_bad} rejected)")

    # ================================================================== tier moves
    def _alloc_slot(self) -> int:
        if not self.free_slots:
            self._evict_fast()
        return self.free_slots.pop()

    def _evict_fast(self):
        cands = [b for ch in self.chats.values() if not ch.active for b in ch.blocks
                 if b.tier == FAST and not b.shared]
        if not cands:
            fast = [(ch.id, ch.active, ch.n_tokens, sum(1 for b in ch.blocks if b.tier == FAST and not b.shared))
                    for ch in self.chats.values()]
            fast = [f for f in fast if f[3]]
            n_shared = sum(1 for b in self.shared if b.tier == FAST)
            raise RuntimeError(f"fast memory full and every block belongs to an active chat: cap {self.cfg.fast_blocks}, "
                               f"free {len(self.free_slots)}, shared {n_shared}, chats holding fast blocks "
                               f"(id, active, tokens, blocks): {fast}")
        victim = min(cands, key=lambda b: (self.chats[b.chat].last_used, -b.index))
        # move the whole quiet chat out at once: its blocks are only useful together
        chat = self.chats[victim.chat]
        for b in chat.blocks:
            if b.tier == FAST and not b.shared:
                self._fast_to_ram(b)
        self._enforce_ram()

    def _fast_to_ram(self, b: Block):
        t = self.pool[b.slot].to("cpu", copy=True)
        if self.dev.type == "cuda":
            t = t.pin_memory()
        b.ram, b.tier = t, RAM
        self.free_slots.append(b.slot)
        b.slot = None
        self.ram_count += 1
        self.stats.moves["fast->ram"] += 1

    def _enforce_ram(self):
        while self.ram_count > self.cfg.ram_blocks:
            cands = [b for ch in self.chats.values() if not ch.active for b in ch.blocks if b.tier == RAM]
            if not cands:
                return
            victim = min(cands, key=lambda b: (self.chats[b.chat].last_used, -b.index))
            chat = self.chats[victim.chat]
            for b in [b for b in chat.blocks if b.tier == RAM]:
                self._ram_down(b)
                if self.ram_count <= self.cfg.ram_blocks:
                    break
        self._enforce_rom()

    def _ram_down(self, b: Block):
        self.ram_count -= 1
        t, b.ram = b.ram, None
        if self.rom is None:  # setup B: thrown away, recomputed if the chat returns
            b.tier = NONE
            self.stats.moves["ram->dropped"] += 1
            return
        b.tier = ROM
        self.stats.moves["ram->rom"] += 1
        if b.rom_version == b.version and (b.chat, b.index) in self.rom_files:
            self.stats.events["rom_write_skipped_clean"] += 1
            return  # ROM already holds exactly this content
        b.pending = t
        ver = b.version
        header = RomHeader(self.model_id, b.chat, b.index, list(b.tokens), b.chain, self.cfg.dtype, list(t.shape))
        self.rom_files.add((b.chat, b.index))

        def done(ok: bool, b=b, ver=ver):  # runs in the writer thread: only posts
            self._rom_done.append((b, ver, ok))

        self.rom.write_async(header, t, done)  # waits for the disk if the write queue is full
        self._apply_rom_done()

    def _apply_rom_done(self):
        """Apply finished ROM writes (caller holds self.lock)."""
        while self._rom_done:
            b, ver, ok = self._rom_done.popleft()
            if b.version != ver:
                continue  # block changed meanwhile: the file is stale and will be rewritten if needed
            b.pending = None
            if ok:
                b.rom_version = ver
            else:
                self.rom_files.discard((b.chat, b.index))
                if b.tier == ROM:
                    b.tier = NONE  # recomputed if the chat comes back

    def _enforce_rom(self):
        if self.rom is None:
            return
        self._apply_rom_done()
        while len(self.rom_files) > self.cfg.rom_blocks:
            cands = [b for ch in self.chats.values() for b in ch.blocks
                     if (b.chat, b.index) in self.rom_files and b.pending is None and not ch.active]
            if not cands:
                return
            victim = min(cands, key=lambda b: (self.chats[b.chat].last_used, -b.index))
            self.rom.delete(victim.chat, victim.index)
            self.rom_files.discard((victim.chat, victim.index))
            victim.rom_version = None
            if victim.tier == ROM:
                victim.tier = NONE
                self.stats.moves["rom->dropped"] += 1

    def _free_block(self, b: Block):
        if b.tier == FAST and b.slot is not None:
            self.free_slots.append(b.slot)
        if b.tier == RAM:
            self.ram_count -= 1
        if self.rom and (b.chat, b.index) in self.rom_files:
            self.rom.delete(b.chat, b.index)
            self.rom_files.discard((b.chat, b.index))
        b.tier, b.slot, b.ram, b.pending = NONE, None, None, None

    # ================================================================== bring a chat back
    def _make_resident(self, chat: Chat):
        recompute_rom = (self.cfg.crossover_tokens is not None and 0 < chat.n_tokens < self.cfg.crossover_tokens)
        todo: list[Block] = []
        for b in chat.blocks:
            if b.shared:
                continue
            self.stats.hits[b.tier if b.tier != NONE else "miss"] += 1
            if b.tier == FAST:
                continue
            src = b.tier
            data = None
            if src == RAM:
                data = b.ram
            elif src == ROM and (b.pending is not None or not recompute_rom):
                if b.pending is not None:
                    data = b.pending
                    self.stats.events["rom_read_from_write_buffer"] += 1
                else:
                    try:
                        _, data = self.rom.read(b.chat, b.index, expect_chain=b.chain)
                    except CorruptBlock as e:
                        self.stats.events[f"rom_rejected: {e}"] += 1
                        self.log(f"[engine] block {b.chat}/{b.index} rejected ({e}) -> recompute")
                        self.rom.delete(b.chat, b.index)
                        self.rom_files.discard((b.chat, b.index))
                        b.rom_version = None
            slot = self._alloc_slot()
            if src == RAM:
                self.ram_count -= 1
                b.ram = None
            b.slot, b.tier = slot, FAST
            if data is not None:
                self.pool[slot].copy_(data.to(self.dev, non_blocking=True))
                self.stats.moves[f"{src}->fast"] += 1
            else:
                todo.append(b)
                if src == ROM:
                    self.stats.events["rom_skipped_recompute_faster"] += int(recompute_rom)
        if todo:
            self._recompute(chat, todo)

    def _recompute(self, chat: Chat, todo: list[Block]):
        """Recompute missing blocks from their tokens, in order, in runs of consecutive blocks."""
        idx = {id(b): i for i, b in enumerate(chat.blocks)}
        order = sorted(todo, key=lambda b: idx[id(b)])
        runs: list[list[Block]] = []
        for b in order:
            if runs and idx[id(runs[-1][-1])] + 1 == idx[id(b)]:
                runs[-1].append(b)
            else:
                runs.append([b])
        for run in runs:
            first = idx[id(run[0])]
            start = sum(len(b.tokens) for b in chat.blocks[:first])
            pk, pv = self._gather(chat.blocks[:first], start)
            toks = [t for b in run for t in b.tokens]
            _, k, v = self.model.forward_cached(torch.tensor(toks, device=self.dev), start, pk, pv)
            off = 0
            for b in run:
                n = len(b.tokens)
                self.pool[b.slot].zero_()
                self.pool[b.slot][:, 0, :, :n].copy_(k[:, :, off:off + n].to(self.dtype))
                self.pool[b.slot][:, 1, :, :n].copy_(v[:, :, off:off + n].to(self.dtype))
                off += n
            self.stats.moves["recomputed"] += len(run)
            self.stats.recomputed_tokens += len(toks)

    def _gather(self, blocks: list[Block], n_tokens: int):
        if not blocks:
            return None, None
        slots = torch.tensor([b.slot for b in blocks], device=self.dev)
        g = self.pool.index_select(0, slots)  # [nb, L, 2, Hkv, B, hd]
        nb, L, _, H, _, hd = g.shape
        g = g.permute(1, 2, 3, 0, 4, 5).reshape(L, 2, H, nb * B, hd)
        # blocks are full except possibly the last one
        g = g[:, :, :, :n_tokens]
        model_dtype = next(self.model.parameters()).dtype
        return g[:, 0].to(model_dtype), g[:, 1].to(model_dtype)

    # ================================================================== public API
    def open(self, chat_id: str, prompt: list[int], prev_len: int | None = None) -> "Session":
        """Start a message: reuse the cached prefix of ``prompt`` and bring it into fast memory."""
        with self.lock:
            assert prompt[:len(self.sys_tokens)] == self.sys_tokens, "prompt must start with the system prompt"
            self._apply_rom_done()
            self.clock += 1
            chat = self.chats.get(chat_id) or self._new_chat(chat_id)
            chat.active = True
            chat.last_used = self.clock
            cached = chat.tokens()
            m = 0
            lim = min(len(cached), len(prompt) - 1)  # always feed at least one token
            while m < lim and cached[m] == prompt[m]:
                m += 1
            m = max(m, len(self.sys_tokens) - len(self.tail_tokens))
            self._truncate(chat, m)
            if prev_len is not None:
                # blocks of the earlier conversation the engine no longer has at all (setup A, lost in a crash)
                self.stats.hits["miss"] += max(0, -(-prev_len // B) - -(-chat.n_tokens // B))
            self._make_resident(chat)
            self.stats.prefill_tokens += len(prompt) - chat.n_tokens
            return Session(self, chat, prompt[chat.n_tokens:])

    def _truncate(self, chat: Chat, m: int):
        keep, n = [], 0
        for b in chat.blocks:
            if n >= m and not b.shared:
                self._free_block(b)
                continue
            if not b.shared and n + len(b.tokens) > m:
                b.tokens = b.tokens[:m - n]
                b.version += 1
                prev = keep[-1].chain if keep else ""
                b.chain = chain_hash(prev, b.tokens)
                if self.rom and (b.chat, b.index) in self.rom_files:
                    self.rom.delete(b.chat, b.index)
                    self.rom_files.discard((b.chat, b.index))
                b.rom_version = None
                if b.tier == ROM and b.pending is None:
                    b.tier = NONE  # will be recomputed from its (shortened) tokens
            keep.append(b)
            n += len(b.tokens)
        chat.blocks = keep

    def _feed(self, chat: Chat, ids: list[int]) -> torch.Tensor:
        with self.lock:
            n = chat.n_tokens
            pk, pv = self._gather(chat.blocks, n)
            logits, k, v = self.model.forward_cached(torch.tensor(ids, device=self.dev), n, pk, pv)
            self._append(chat, ids, k, v)
            return logits[-1]

    def _append(self, chat: Chat, ids: list[int], k: torch.Tensor, v: torch.Tensor):
        off = 0
        while off < len(ids):
            last = chat.blocks[-1] if chat.blocks else None
            if last is None or last.shared or len(last.tokens) >= B:
                idx = len(chat.blocks)
                blk = Block(chat.id, idx, [], last.chain if last else "")
                blk.slot = self._alloc_slot()
                self.pool[blk.slot].zero_()
                blk.tier = FAST
                chat.blocks.append(blk)
                last = blk
            prev_chain = chat.blocks[-2].chain if len(chat.blocks) > 1 else ""
            room = B - len(last.tokens)
            n = min(room, len(ids) - off)
            pos = len(last.tokens)
            self.pool[last.slot][:, 0, :, pos:pos + n].copy_(k[:, :, off:off + n].to(self.dtype))
            self.pool[last.slot][:, 1, :, pos:pos + n].copy_(v[:, :, off:off + n].to(self.dtype))
            last.tokens = last.tokens + ids[off:off + n]
            last.chain = chain_hash(prev_chain, last.tokens)
            last.version += 1
            off += n

    def close(self, chat: Chat):
        with self.lock:
            chat.active = False
            self.clock += 1
            chat.last_used = self.clock
            if not self.cfg.keep_cache:  # setup A
                for b in chat.blocks:
                    if not b.shared:
                        self._free_block(b)
                chat.blocks = [b for b in chat.blocks if b.shared]
                del self.chats[chat.id]
            self._enforce_ram()

    def prefetch(self, chat_id: str):
        """Optional extra: start reading a chat's ROM blocks into RAM while the customer types."""
        if not self.prefetcher:
            return None
        return self.prefetcher.submit(self._prefetch, chat_id)

    def _prefetch(self, chat_id: str):
        with self.lock:
            self._apply_rom_done()
            chat = self.chats.get(chat_id)
            if chat is None or chat.active:
                return 0
            self.clock += 1
            chat.last_used = self.clock  # it is about to be used: don't evict what we fetch
            todo = [(b, b.version) for b in chat.blocks if b.tier == ROM and b.pending is None]
        n = 0
        for b, ver in todo:
            try:
                _, data = self.rom.read(b.chat, b.index, expect_chain=b.chain)
            except CorruptBlock:
                continue  # the normal path will notice and recompute
            with self.lock:
                if b.tier == ROM and b.version == ver and not self.chats[chat_id].active:
                    b.ram, b.tier = data, RAM
                    self.ram_count += 1
                    self.stats.moves["rom->ram(prefetch)"] += 1
                    n += 1
        return n

    def flush(self):
        if self.rom:
            self.rom.flush()
            with self.lock:
                self._apply_rom_done()

    def shutdown(self):
        if self.rom:
            self.rom.flush()
            self.rom.close()
        if self.prefetcher:
            self.prefetcher.shutdown(wait=True)

    def usage(self) -> dict:
        with self.lock:
            fast_used = self.cfg.fast_blocks - len(self.free_slots)
            return {"fast_used": fast_used, "fast_cap": self.cfg.fast_blocks, "ram_used": self.ram_count,
                    "ram_cap": self.cfg.ram_blocks, "rom_used": len(self.rom_files),
                    "rom_cap": self.cfg.rom_blocks, "shared_blocks": len(self.shared)}

    def report(self) -> dict:
        return self.stats.as_dict(self.rom) | {"usage": self.usage(), "block_bytes": self.block_bytes}


class Session:
    """One message of one chat. Feed the rest of the prompt, then generated tokens."""

    def __init__(self, engine: Engine, chat: Chat, pending: list[int]):
        self.engine, self.chat, self.pending = engine, chat, pending
        self.t_open = time.perf_counter()
        self.ttft: float | None = None

    def prefill(self) -> torch.Tensor:
        logits = self.engine._feed(self.chat, self.pending)
        self.pending = []
        return logits

    def feed(self, ids: list[int]) -> torch.Tensor:
        return self.engine._feed(self.chat, ids)

    def mark_first_token(self):
        if self.ttft is None:
            self.ttft = time.perf_counter() - self.t_open

    def close(self):
        self.engine.close(self.chat)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
