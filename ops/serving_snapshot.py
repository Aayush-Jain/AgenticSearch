"""Writes a JSON snapshot of the serving stack: llama-server /props on the agent and coordinator
ports (chat templates replaced by their sha256) and the running llama-server command lines.

Usage: serving_snapshot.py OUT_JSON [agents=PORT] [coordinator=PORT]. Called by ops/stage1_run.sh at
preflight (default ports) and by ops/colab/vm/rows.sh (its own ports); research records read it as
provenance.serving_snapshot. Never fails the caller: unreachable parts are recorded as null."""

import hashlib
import json
import subprocess
import sys
import time
import urllib.request

PORTS = {"agents": 8000, "coordinator": 8001}
DROP = ("chat_template", "media_marker")


def props(port: int) -> dict | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=5) as r:
            data = json.load(r)
    except Exception:
        return None
    if isinstance(data.get("chat_template"), str):
        data["chat_template_sha256"] = hashlib.sha256(data["chat_template"].encode()).hexdigest()
    return {k: v for k, v in data.items() if k not in DROP}


def llama_args() -> list[str]:
    try:
        out = subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True, timeout=10).stdout
        if not out.strip():
            out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return []
    return sorted(line.strip() for line in out.splitlines() if "llama-server" in line.split(" ", 1)[0])


def main() -> None:
    ports = PORTS | {k: int(v) for k, v in (a.split("=", 1) for a in sys.argv[2:])}
    snap = {
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "props": {name: props(port) for name, port in ports.items()},
        "llama_server_args": llama_args(),
    }
    with open(sys.argv[1], "w") as f:
        json.dump(snap, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
