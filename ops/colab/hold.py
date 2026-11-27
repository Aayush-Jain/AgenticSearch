"""Colab keep-alive cell, sent by `ops/colab/colab.sh hold` through `colab exec --timeout 0`.

Colab keeps a VM assigned only while a kernel execution is running; processes started over ssh don't
count, and the VM is reclaimed soon after the last connection closes. With Google AI Ultra's background
execution, this cell keeps running when the controller disconnects or sleeps. It prints a heartbeat every
minute and returns when logs/colab/release exists, or after MAX_IDLE_MIN minutes with no stage running,
so an idle VM stops using compute units. The controller prepends `MAX_IDLE_MIN = <minutes>`."""

import os
import subprocess
import time
from pathlib import Path

ROOT = Path("/content/AgenticSearch")
MAX_IDLE_MIN = globals().get("MAX_IDLE_MIN", 60)


def stage_label() -> str:
    for sub in ("logs/colab/pids", "logs/trackb/pids"):
        pids = ROOT / sub
        try:
            os.kill(int((pids / "stage.pid").read_text()), 0)
            return (pids / "stage.label").read_text().strip()
        except (OSError, ValueError):
            continue
    return ""


idle_since = time.time()
while True:
    if (ROOT / "logs/colab/release").exists():
        (ROOT / "logs/colab/release").unlink()
        print("release requested; the hold ends", flush=True)
        break
    label = stage_label()
    if label:
        idle_since = time.time()
    idle_min = (time.time() - idle_since) / 60
    if idle_min > MAX_IDLE_MIN:
        print(f"no stage for {idle_min:.0f} min; the hold ends so Colab can reclaim the VM", flush=True)
        break
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()  # fmt: skip
    beat = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} stage={label or '-'} idle={idle_min:.0f}m gpu={gpu}"
    if (ROOT / "logs/colab").is_dir():
        (ROOT / "logs/colab/hold.beat").write_text(beat + "\n")
    print(beat, flush=True)
    time.sleep(60)
