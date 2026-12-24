"""Run one pipeline stage from a Kaggle notebook cell, with live output:

    %run /kaggle/working/bayard-slm/scripts/kaggle_stage.py

Reads STAGE (and the other settings) from the environment set in the cell above.
Why not a %%bash cell: Kaggle shows a %%bash cell's output only at the very end, and a leftover background
process that still holds the output pipe (as happened after the sweep) keeps such a cell "running" for hours,
burning GPU quota. Here we wait for the stage itself, stop reading a few seconds later, and kill any leftovers.
"""
import os
import signal
import subprocess
import threading
import time

REPO = os.environ.get("SLM_REPO", "/kaggle/working/bayard-slm")
stage = os.environ.get("STAGE", "data")
os.environ.setdefault("WORK", "/kaggle/working")
os.environ.setdefault("SCRATCH", "/tmp/slm")
os.environ["PYTHONUNBUFFERED"] = "1"
log_path = os.path.join(os.environ["WORK"], f"{stage}.log")
t0 = time.time()
print(f"[kaggle_stage] {stage}: started; full log in {log_path}", flush=True)
with open(log_path, "a") as log:
    p = subprocess.Popen(["bash", "scripts/pipeline.sh", stage], cwd=REPO, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)

    def pump():
        for line in p.stdout:
            log.write(line)
            log.flush()
            if "\r" in line and "it/s" in line:  # progress bars: keep only the last state
                line = line.split("\r")[-1]
            print(line, end="", flush=True)

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    rc = p.wait()
    reader.join(timeout=15)  # a leftover child may keep the pipe open: do not wait for it
    try:
        os.killpg(p.pid, signal.SIGTERM)  # stop leftovers (frees GPU memory)
    except (ProcessLookupError, PermissionError):
        pass
mins = (time.time() - t0) / 60
if rc != 0:
    raise SystemExit(f"[kaggle_stage] {stage}: FAILED (exit code {rc}) after {mins:.0f} min; see {log_path}")
print(f"\n[kaggle_stage] {stage}: finished OK in {mins:.0f} min. If this is an interactive session, "
      f"press the power button now to stop using GPU quota.", flush=True)
