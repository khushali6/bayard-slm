"""Download the trained model (weights + tokenizer + calibration) into artifacts/final.

    python scripts/download_model.py [--repo you/bayard-slm-1b] [--out artifacts/final]
"""
import argparse

REPO = "khushali678/bayard-slm-1b"  # public; the pre-trained base model is under base/

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=REPO)
ap.add_argument("--out", default="artifacts/final")
a = ap.parse_args()
from huggingface_hub import snapshot_download  # noqa: E402

path = snapshot_download(repo_id=a.repo, local_dir=a.out, allow_patterns=["*.json", "*.pt"], ignore_patterns=["base/*"])
print(f"model in {path}  (https://huggingface.co/{a.repo})")
