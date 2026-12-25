"""ROM tier: KV blocks on SSD/flash, one file per block.

File layout (little endian):
    b"SLMKV001" | u32 header_len | header (JSON) | payload (raw tensor bytes) | 16-byte blake2b(header+payload)

The header carries the model fingerprint, the chat id, the block index, the
block's own token ids and a hash chained over every token up to the end of
the block. A block is only used if the checksum, the model id and the token
chain all match; otherwise it is thrown away and recomputed.

Writes go to a temp file and are renamed into place (atomic on POSIX), on a
background thread, so no chat waits for the disk and a crash never leaves a
half-written file that looks valid.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

MAGIC = b"SLMKV001"
DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def chain_hash(prev: str, tokens: list[int]) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(prev.encode())
    h.update(np.asarray(tokens, dtype=np.int64).tobytes())
    return h.hexdigest()


def _to_bytes(t: torch.Tensor) -> bytes:
    t = t.detach().contiguous().cpu()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16).numpy().tobytes()
    return t.numpy().tobytes()


def _from_bytes(b: bytes, dtype: str, shape: list[int]) -> torch.Tensor:
    if dtype == "bfloat16":
        return torch.frombuffer(bytearray(b), dtype=torch.int16).view(torch.bfloat16).reshape(shape)
    return torch.frombuffer(bytearray(b), dtype=DTYPES[dtype]).reshape(shape)


class CorruptBlock(Exception):
    pass


@dataclass
class RomHeader:
    model: str
    chat: str
    index: int
    tokens: list[int]
    chain: str
    dtype: str
    shape: list[int]


class RomStore:
    def __init__(self, root: str | Path, model_id: str, max_queue: int = 0):
        self.root = Path(root)
        self.blocks_dir = self.root / "blocks"
        self.blocks_dir.mkdir(parents=True, exist_ok=True)
        self.model_id = model_id
        self.bytes_written = 0
        self.bytes_read = 0
        self.writes = 0
        self.reads = 0
        self.write_seconds = 0.0
        self.max_queue = 0
        # max_queue > 0: a full queue makes write_async wait for the disk instead of holding more blocks in
        # memory (the completion callback must not take the caller's lock; the engine's only posts)
        self.q: queue.Queue = queue.Queue(maxsize=max_queue)
        self._stop = False
        self.worker = threading.Thread(target=self._run, daemon=True, name="rom-writer")
        self.worker.start()

    # ------------------------------------------------------------------ paths
    def path(self, chat: str, index: int) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in chat)
        return self.blocks_dir / safe / f"{index:06d}.kv"

    # ------------------------------------------------------------------ write (background)
    def write_async(self, header: RomHeader, tensor: torch.Tensor, on_done=None) -> None:
        # the caller hands over a private CPU copy (the block's RAM copy, which it no longer uses): no clone
        self.q.put((header, tensor.detach().cpu(), on_done))
        self.max_queue = max(self.max_queue, self.q.qsize())

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                self.q.task_done()
                return
            header, tensor, on_done = item
            try:
                self.write_sync(header, tensor)
                if on_done:
                    on_done(True)
            except Exception as e:  # disk full etc: the block simply stays recomputable
                print(f"[rom] write failed: {e}")
                if on_done:
                    on_done(False)
            finally:
                self.q.task_done()

    def write_sync(self, header: RomHeader, tensor: torch.Tensor) -> int:
        t0 = time.perf_counter()
        payload = _to_bytes(tensor)
        hb = json.dumps(header.__dict__, separators=(",", ":")).encode()
        digest = hashlib.blake2b(hb + payload, digest_size=16).digest()
        p = self.path(header.chat, header.index)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".tmp{threading.get_ident()}")
        with open(tmp, "wb") as f:
            f.write(MAGIC + struct.pack("<I", len(hb)) + hb + payload + digest)
        os.replace(tmp, p)
        n = len(MAGIC) + 4 + len(hb) + len(payload) + 16
        self.bytes_written += n
        self.writes += 1
        self.write_seconds += time.perf_counter() - t0
        return n

    def flush(self):
        self.q.join()

    def close(self):
        self.q.put(None)
        self.worker.join(timeout=30)

    # ------------------------------------------------------------------ read
    def read_header(self, p: Path) -> RomHeader:
        with open(p, "rb") as f:
            if f.read(8) != MAGIC:
                raise CorruptBlock("bad magic")
            (hl,) = struct.unpack("<I", f.read(4))
            return RomHeader(**json.loads(f.read(hl)))

    def read(self, chat: str, index: int, expect_chain: str | None = None,
             drop_page_cache: bool = False) -> tuple[RomHeader, torch.Tensor]:
        p = self.path(chat, index)
        if drop_page_cache and hasattr(os, "posix_fadvise"):
            try:
                fd = os.open(p, os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(fd)
            except OSError:
                pass
        try:
            raw = p.read_bytes()
        except FileNotFoundError:
            raise CorruptBlock("missing")
        self.bytes_read += len(raw)
        self.reads += 1
        if len(raw) < 28 or raw[:8] != MAGIC:
            raise CorruptBlock("bad magic")
        (hl,) = struct.unpack("<I", raw[8:12])
        hb = raw[12:12 + hl]
        payload = raw[12 + hl:-16]
        if hashlib.blake2b(hb + payload, digest_size=16).digest() != raw[-16:]:
            raise CorruptBlock("checksum mismatch")
        try:
            header = RomHeader(**json.loads(hb))
        except Exception:
            raise CorruptBlock("bad header")
        if header.model != self.model_id:
            raise CorruptBlock("written by a different model")
        if expect_chain is not None and header.chain != expect_chain:
            raise CorruptBlock("token chain mismatch")
        return header, _from_bytes(payload, header.dtype, header.shape)

    def delete(self, chat: str, index: int):
        try:
            self.path(chat, index).unlink()
        except FileNotFoundError:
            pass

    def scan(self) -> dict[str, dict[int, Path]]:
        """All block files on disk, by chat (used after a restart)."""
        out: dict[str, dict[int, Path]] = {}
        for d in self.blocks_dir.iterdir():
            if not d.is_dir():
                continue
            for f in d.glob("*.kv"):
                out.setdefault(d.name, {})[int(f.stem)] = f
        return out

    def disk_bytes(self) -> int:
        return sum(f.stat().st_size for f in self.blocks_dir.rglob("*.kv"))
