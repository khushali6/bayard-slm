"""Download the trained model (weights + tokenizer + calibration) into artifacts/final.

    python scripts/download_model.py [--repo you/bayard-slm-1b] [--out artifacts/final]
"""
import argparse

REPO = "khushali678/bayard-slm-1b"  # set this after `python scripts/upload_model.py`

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=REPO)
ap.add_argument("--out", default="artifacts/final")
a = ap.parse_args()
from huggingface_hub import snapshot_download  # noqa: E402

path = snapshot_download(repo_id=a.repo, local_dir=a.out, allow_patterns=["*.json", "*.pt"])
print(f"model in {path}  (https://huggingface.co/{a.repo})")
