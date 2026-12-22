"""Carry runs and models between Kaggle sessions through one private Hugging Face repo (free).

    python -m slm.train.hf_sync push --repo you/bayard-slm-work --local runs/pretrain_1b --remote runs/pretrain_1b
    python -m slm.train.hf_sync pull --repo you/bayard-slm-work --remote runs/pretrain_1b --local runs/pretrain_1b

Only the newest checkpoint is kept remotely (old ones are deleted in the same commit and the
history is squashed, so storage does not grow). The token comes from $HF_TOKEN.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def api():
    from huggingface_hub import HfApi

    return HfApi(token=os.environ.get("HF_TOKEN"))


def push(repo: str, local: str | Path, remote: str):
    a = api()
    a.create_repo(repo, private=True, exist_ok=True, repo_type="model")
    a.upload_folder(repo_id=repo, folder_path=str(local), path_in_repo=remote,
                    ignore_patterns=["*.tmp/*", "*.tmp*"], delete_patterns=["ckpt_*"])  # relative to path_in_repo: drop older checkpoints
    try:
        a.super_squash_history(repo_id=repo)
    except Exception as e:  # not fatal: only storage
        print(f"[hf] squash skipped: {e}")
    print(f"[hf] pushed {local} -> hf://{repo}/{remote}", flush=True)


def pull(repo: str, remote: str, local: str | Path) -> bool:
    """Download hf://repo/remote into `local`. Files are downloaded next to `local` and renamed into place,
    so a 13 GB checkpoint is never stored twice (no copy out of the HF cache)."""
    import shutil

    from huggingface_hub import snapshot_download

    local = Path(local)
    stage = local.parent / f".hf_pull_{local.name}"
    try:
        snapshot_download(repo_id=repo, allow_patterns=[f"{remote}/*"], local_dir=stage,
                          token=os.environ.get("HF_TOKEN"))
    except Exception as e:
        print(f"[hf] nothing to pull from {repo}/{remote}: {e}")
        shutil.rmtree(stage, ignore_errors=True)
        return False
    src = stage / remote
    if not src.exists():
        print(f"[hf] {repo} has no {remote}")
        shutil.rmtree(stage, ignore_errors=True)
        return False
    local.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.rglob("*")):
        if f.is_file():
            dst = local / f.relative_to(src)
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.replace(f, dst)
    shutil.rmtree(stage, ignore_errors=True)
    print(f"[hf] pulled hf://{repo}/{remote} -> {local}", flush=True)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["push", "pull"])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--local", required=True)
    ap.add_argument("--remote", required=True)
    a = ap.parse_args(argv)
    push(a.repo, a.local, a.remote) if a.cmd == "push" else pull(a.repo, a.remote, a.local)


if __name__ == "__main__":
    main()
