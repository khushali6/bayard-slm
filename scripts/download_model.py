"""Download the trained model (weights + tokenizer + calibration) into artifacts/final.

    python scripts/download_model.py [--repo you/bayard-slm-1b] [--out artifacts/final]

Hugging Face serves large files through its "Xet" storage by default. Some networks block that host; if the
first try fails, the download is retried once with the classic HTTP download (HF_HUB_DISABLE_XET=1).
At the end every file is checked: weights present, sizes plausible, config and tokenizer readable.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = "khushali678/bayard-slm-1b"  # public; the pre-trained base model is under base/
NEEDED = ["model.pt", "config.json", "tokenizer.json", "meta.json", "calibration.json"]


def download(repo: str, out: str) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=repo, local_dir=out, allow_patterns=["*.json", "*.pt"], ignore_patterns=["base/*"])


def check(out: str) -> list[str]:
    d = Path(out)
    problems = [f"missing {n}" for n in NEEDED if not (d / n).exists()]
    if (d / "model.pt").exists() and (d / "model.pt").stat().st_size < 500_000_000:
        problems.append(f"model.pt is only {(d / 'model.pt').stat().st_size} bytes (incomplete download?)")
    for n in ("config.json", "tokenizer.json"):
        try:
            json.loads((d / n).read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            problems.append(f"{n} unreadable: {e}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--out", default="artifacts/final")
    ap.add_argument("--_retry", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    try:
        download(a.repo, a.out)
    except Exception as e:  # noqa: BLE001
        if a._retry or os.environ.get("HF_HUB_DISABLE_XET") == "1":
            print(f"download failed: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
        print(f"first try failed ({type(e).__name__}); retrying with the classic HTTP download...", file=sys.stderr)
        env = {**os.environ, "HF_HUB_DISABLE_XET": "1"}  # read when huggingface_hub is imported: new process
        return subprocess.call([sys.executable, __file__, "--repo", a.repo, "--out", a.out, "--_retry"], env=env)
    problems = check(a.out)
    if problems:
        print("download incomplete: " + "; ".join(problems), file=sys.stderr)
        return 1
    size = (Path(a.out) / "model.pt").stat().st_size / 1e9
    print(f"model in {a.out} ({size:.1f} GB, all files checked)  (https://huggingface.co/{a.repo})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
