"""Pre-training and fine-tuning loop (our own; no Trainer libraries).

    # one GPU / CPU
    python -m slm.train.trainer --model s20m --data data/tokens --out runs/s20m --tokens 2e8
    # 2x T4 on Kaggle, the 1B model sharded with FSDP2, fp16 with our own loss scaler
    torchrun --nproc_per_node 2 -m slm.train.trainer --model 1b --fsdp --dtype fp16 --grad-ckpt ...

* Resumes automatically from the newest complete checkpoint in --out (model, optimizer, loss
  scale, step, data position), so a killed session continues where it stopped, not from zero.
* Checkpoints are written to a temp dir and renamed when complete: a crash mid-save never
  leaves a checkpoint that looks valid. --stop-after-hours saves and exits cleanly before a
  notebook's time limit.
* Logs one JSON line per step to <out>/log.jsonl (loss, lr, grad norm, tokens, FLOPs, tok/s).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

import torch
import torch.distributed as dist

from ..config import get_config
from ..model import SLM
from .data import SFTData, TokenWindows


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="s20m")
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--task", choices=["pretrain", "sft"], default="pretrain")
    ap.add_argument("--data", default="data/tokens", help="dir with train.bin/val.bin (pretrain)")
    ap.add_argument("--sft-train", default="data/jobs/train.jsonl")
    ap.add_argument("--sft-val", default="data/jobs/dev.jsonl")
    ap.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    ap.add_argument("--init", default=None, help="model dir to start from (SFT: the exported pretrained model)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--tokens", type=float, default=None, help="train on this many tokens (sets max steps)")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--epochs", type=float, default=None, help="SFT: passes over the training examples")
    ap.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="bf16")
    ap.add_argument("--fsdp", action="store_true")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-windows", type=int, default=64)
    ap.add_argument("--save-every-min", type=float, default=30.0)
    ap.add_argument("--stop-after-hours", type=float, default=None)
    ap.add_argument("--no-save", action="store_true", help="never write a checkpoint (throughput tests)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--hf-repo", default=None, help="optional: push checkpoints to this private HF repo")
    ap.add_argument("--hf-every-min", type=float, default=120.0, help="push at most this often (and always at the end)")
    return ap.parse_args(argv)


# ----------------------------------------------------------------------------- distributed helpers
def dist_setup():
    local = int(os.environ.get("LOCAL_RANK", 0))
    dev = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(local)
    if "RANK" in os.environ and not dist.is_initialized():
        import datetime

        # 60 min: rank 0 may spend minutes pushing a 13 GB checkpoint to HF while the other rank waits at a barrier
        kw = {"timeout": datetime.timedelta(minutes=60)}
        if dev.type == "cuda":
            kw["device_id"] = dev
        dist.init_process_group("nccl" if dev.type == "cuda" else "gloo", **kw)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    return rank, world, dev


def all_reduce(t: torch.Tensor, op=None) -> torch.Tensor:
    if dist.is_initialized():
        dist.all_reduce(t, op=op or dist.ReduceOp.SUM)
    return t


def local(t: torch.Tensor) -> torch.Tensor:
    return t.to_local() if hasattr(t, "to_local") else t


class LossScaler:
    """Dynamic loss scaling for fp16 (works with sharded FSDP2 gradients)."""

    def __init__(self, enabled: bool, init: float = 2.0 ** 15, growth_interval: int = 500):
        self.enabled, self.scale, self.good, self.interval = enabled, init if enabled else 1.0, 0, growth_interval

    def state_dict(self):
        return {"scale": self.scale, "good": self.good}

    def load_state_dict(self, d):
        self.scale, self.good = d["scale"], d["good"]

    def unscale_clip_check(self, params, clip: float, sharded: bool, dev) -> tuple[bool, float]:
        grads = [local(p.grad) for p in params if p.grad is not None]
        sq = torch.zeros(1, device=dev, dtype=torch.float32)
        for g in grads:
            sq += g.detach().float().pow(2).sum()
        if sharded:
            all_reduce(sq)
        norm = math.sqrt(float(sq)) / self.scale
        finite = math.isfinite(norm)
        if not finite:
            return False, float("nan")
        coef = (1.0 / self.scale) * min(1.0, clip / (norm + 1e-6))
        for g in grads:
            g.mul_(coef)
        return True, norm

    def update(self, finite: bool):
        if not self.enabled:
            return
        if not finite:
            self.scale = max(self.scale / 2, 1.0)
            self.good = 0
        else:
            self.good += 1
            if self.good % self.interval == 0:
                self.scale *= 2


def lr_at(step: int, max_steps: int, a) -> float:
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    p = min(1.0, (step - a.warmup) / max(1, max_steps - a.warmup))
    return a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * p)))


# ----------------------------------------------------------------------------- checkpoints
def latest_ckpt(out: Path) -> Path | None:
    cks = sorted((p for p in out.glob("ckpt_*") if p.is_dir() and (p / "DONE").exists()),
                 key=lambda p: int(p.name.split("_")[1]))
    return cks[-1] if cks else None


def save_ckpt(out: Path, step: int, model, opt, state: dict, rank: int):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict

    tmp = out / f"ckpt_{step:07d}.tmp"
    if rank == 0:
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
    barrier()
    msd, osd = get_state_dict(model, opt)
    dcp.save({"model": msd, "optim": osd}, checkpoint_id=str(tmp))
    barrier()
    if rank == 0:
        (tmp / "trainer_state.json").write_text(json.dumps(state, indent=1))
        (tmp / "DONE").write_text("ok")
        final = out / f"ckpt_{step:07d}"
        shutil.rmtree(final, ignore_errors=True)
        tmp.rename(final)
        for old in out.glob("ckpt_*"):  # keep only the newest complete checkpoint (disk quota)
            if old != final:
                shutil.rmtree(old, ignore_errors=True)
    barrier()


def load_ckpt(path: Path, model, opt) -> dict:
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

    msd, osd = get_state_dict(model, opt)
    sd = {"model": msd, "optim": osd}
    dcp.load(sd, checkpoint_id=str(path))
    set_state_dict(model, opt, model_state_dict=sd["model"], optim_state_dict=sd["optim"])
    return json.loads((path / "trainer_state.json").read_text())


def barrier():
    if dist.is_initialized():
        dist.barrier()


def push_hf(repo: str, run_dir: Path, rank: int):
    """Copy the run (newest checkpoint + logs) to a private HF repo so the next session can resume."""
    if rank != 0 or not repo:
        return
    try:
        from .hf_sync import push

        push(repo, run_dir, f"runs/{run_dir.name}")
    except Exception as e:
        print(f"[ckpt] HF push failed (training continues): {e}", flush=True)


# ----------------------------------------------------------------------------- main
def main(argv=None):
    a = parse(argv)
    rank, world, dev = dist_setup()
    out = Path(a.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    barrier()
    torch.manual_seed(a.seed)

    # ---------------- data
    if a.task == "pretrain":
        train = TokenWindows(os.path.join(a.data, "train.bin"), a.seq_len, seed=a.seed)
        val = TokenWindows(os.path.join(a.data, "val.bin"), a.seq_len, seed=a.seed)
        vocab = a.vocab_size
    else:
        from ..tok.tokenizer import Tok

        tok = Tok(a.tokenizer)
        train = SFTData(a.sft_train, tok, a.seq_len, seed=a.seed)
        val = SFTData(a.sft_val, tok, a.seq_len, seed=a.seed + 1, multi_turn_frac=0.0)
        vocab = tok.vocab_size
        if rank == 0:
            print(f"[sft] {len(train)} train items ({train.dropped} too long dropped), {len(val)} val", flush=True)

    # ---------------- model
    if a.init:
        from ..io import load_model

        model = load_model(a.init, "cpu", torch.float32)
        cfg = model.cfg
    else:
        cfg = get_config(a.model, vocab_size=vocab)
        cfg.max_seq_len = max(cfg.max_seq_len, a.seq_len)
        model = SLM(cfg)
    model.grad_checkpoint = a.grad_ckpt
    n_params = cfg.n_params()
    half = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[a.dtype]

    if a.fsdp and dist.is_initialized():
        try:
            from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
        except ImportError:  # torch < 2.6
            from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard

        # cast_forward_inputs=False: FSDP would cast each layer's inputs (also the fp32 RoPE tables) to fp16 in the
        # forward but not in the checkpoint recompute (which runs during backward), and torch then refuses the
        # recompute (dtype mismatch, seen on Kaggle with torch 2.11). Activations are fp16 anyway: they come out of
        # fp16 parameters.
        mp = MixedPrecisionPolicy(param_dtype=half, reduce_dtype=torch.float32, cast_forward_inputs=False)
        model = model.to(dev)
        for layer in model.layers:
            fully_shard(layer, mp_policy=mp)
        fully_shard(model, mp_policy=mp)
        autocast = torch.autocast(dev.type, enabled=False)
        sharded = True
    else:
        model = model.to(dev)
        if dist.is_initialized():
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[dev.index] if dev.type == "cuda" else None)
        autocast = torch.autocast(dev.type, dtype=half, enabled=a.dtype != "fp32")
        sharded = False
    core = model.module if hasattr(model, "module") else model
    fwd = torch.compile(model) if a.compile else model

    decay = [p for n, p in core.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in core.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8)
    scaler = LossScaler(a.dtype == "fp16")
    params = [p for p in core.parameters()]

    tokens_per_step = a.micro_batch * a.grad_accum * world * a.seq_len
    if a.max_steps:
        max_steps = a.max_steps
    elif a.tokens:
        max_steps = int(a.tokens // tokens_per_step)
    elif a.epochs and a.task == "sft":
        max_steps = int(a.epochs * len(train) / (a.micro_batch * a.grad_accum * world))
    else:
        raise SystemExit("give --tokens, --max-steps or --epochs")
    flops_tok = cfg.flops_per_token(a.seq_len)

    # ---------------- resume
    step, tokens_seen, hours_used = 0, 0, 0.0
    ck = latest_ckpt(out)
    if ck is not None:
        st = load_ckpt(ck, model, opt)
        step, tokens_seen, hours_used = st["step"], st["tokens"], st.get("hours", 0.0)
        scaler.load_state_dict(st["scaler"])
        if rank == 0:
            print(f"[resume] from {ck.name}: step {step}, {tokens_seen / 1e6:.1f}M tokens, {hours_used:.2f} h so far", flush=True)
    elif rank == 0:
        meta = {"config": json.loads(cfg.to_json()), "args": vars(a), "world": world, "n_params": n_params,
                "tokens_per_step": tokens_per_step, "max_steps": max_steps,
                "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
        (out / "run.json").write_text(json.dumps(meta, indent=1))
        print(f"[start] {cfg.name}: {n_params / 1e6:.1f}M params, {max_steps} steps x {tokens_per_step} tokens "
              f"= {max_steps * tokens_per_step / 1e9:.3f}B tokens, world={world}", flush=True)

    log = open(out / "log.jsonl", "a") if rank == 0 else None
    t_session = time.time()
    t_last_save = time.time()
    model.train()

    def evaluate() -> float:
        model.eval()
        tot = torch.zeros(2, device=dev)
        with torch.no_grad():
            if a.task == "pretrain":
                it = val.eval_batches(a.eval_windows, a.micro_batch, rank, world)
            else:
                n = min(len(val), a.eval_windows * 4)
                it = (val.batch(0, i, 1, rank, world, a.micro_batch) for i in range(max(1, n // (a.micro_batch * world))))
            for x, y in it:
                x, y = x.to(dev), y.to(dev)
                with autocast:
                    _, loss = fwd(x, y)
                k = (y != -100).sum()
                tot += torch.stack([loss.float() * k, k.float()])
        all_reduce(tot)
        model.train()
        return float(tot[0] / tot[1].clamp(min=1))

    last_push = [time.time()]

    def checkpoint(reason: str):
        state = {"step": step, "tokens": tokens_seen, "hours": hours_used + (time.time() - t_session) / 3600,
                 "scaler": scaler.state_dict(), "reason": reason}
        save_ckpt(out, step, model, opt, state, rank)
        if a.hf_repo and (reason != "periodic" or (time.time() - last_push[0]) / 60 >= a.hf_every_min):
            if log:
                log.flush()
            push_hf(a.hf_repo, out, rank)
            last_push[0] = time.time()
        barrier()

    while step < max_steps:
        t0 = time.time()
        lr = lr_at(step, max_steps, a)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_acc = torch.zeros(1, device=dev)
        n_tok = 0
        for micro in range(a.grad_accum):
            x, y = train.batch(step, micro, a.grad_accum, rank, world, a.micro_batch)
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            sync = micro == a.grad_accum - 1
            if hasattr(model, "no_sync") and not sync:
                ctx = model.no_sync()
            else:
                import contextlib

                ctx = contextlib.nullcontext()
            with ctx:
                with autocast:
                    _, loss = fwd(x, y)
                (loss * scaler.scale / a.grad_accum).backward()
            loss_acc += loss.detach().float() / a.grad_accum
            n_tok += int((y != -100).sum())
        finite, gnorm = scaler.unscale_clip_check(params, a.clip, sharded, dev)
        if dist.is_initialized():  # every rank must agree on skipping
            f = torch.tensor([1.0 if finite else 0.0], device=dev)
            dist.all_reduce(f, op=dist.ReduceOp.MIN)
            finite = bool(f.item() > 0)
        if finite:
            opt.step()
        opt.zero_grad(set_to_none=True)
        scaler.update(finite)
        all_reduce(loss_acc)
        loss_v = float(loss_acc) / world
        step += 1
        tok_world = n_tok * world
        tokens_seen += tok_world
        dt = time.time() - t0

        if rank == 0 and (step % a.log_every == 0 or step == 1):
            rec = {"step": step, "loss": round(loss_v, 4), "lr": lr, "gnorm": round(gnorm, 3) if finite else None,
                   "skipped": not finite, "scale": scaler.scale, "tokens": tokens_seen,
                   "flops": tokens_seen * flops_tok, "tok_s": round(tok_world / dt),
                   "hours": round(hours_used + (time.time() - t_session) / 3600, 4)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
        if step % a.eval_every == 0 or step == max_steps:
            vl = evaluate()
            if rank == 0:
                rec = {"step": step, "val_loss": round(vl, 4), "val_ppl": round(math.exp(min(vl, 20)), 2),
                       "tokens": tokens_seen, "flops": tokens_seen * flops_tok}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(json.dumps(rec), flush=True)
        stop_now = a.stop_after_hours and (time.time() - t_session) / 3600 >= a.stop_after_hours
        if not a.no_save and (step == max_steps or stop_now or (time.time() - t_last_save) / 60 >= a.save_every_min):
            checkpoint("end" if step == max_steps else ("time limit" if stop_now else "periodic"))
            t_last_save = time.time()
        if stop_now:
            if rank == 0:
                print(f"[stop] time budget reached at step {step}; rerun the same command to continue", flush=True)
            break

    if rank == 0 and log:
        log.close()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
