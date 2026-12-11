#!/usr/bin/env python3
"""Serves runs/track-b/dashboard_looped.html on 127.0.0.1:8765 and silently refreshes every 120s."""
from __future__ import annotations

import functools
import http.server
import json
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SERVE_DIR = ROOT / "runs" / "track-b"
PORT = 8765
INTERVAL_S = 120
SESSIONS_FILE = Path.home() / ".config" / "colab-cli" / "sessions.json"


def _has_gpu_session() -> bool:
    try:
        data = json.loads(SESSIONS_FILE.read_text())
        s = data.get("trackb-looped") or {}
        return s.get("variant") == "GPU" and bool(s.get("endpoint"))
    except Exception:
        return False


def _refresh_loop() -> None:
    while True:
        try:
            if _has_gpu_session():
                subprocess.run(["ops/colab/colab_looped.sh", "pull"], cwd=ROOT, check=False, timeout=90)
        except Exception:
            pass
        time.sleep(INTERVAL_S)


def main() -> None:
    t = threading.Thread(target=_refresh_loop, daemon=True)
    t.start()
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(SERVE_DIR))
    http.server.ThreadingHTTPServer.allow_reuse_address = True
    with http.server.ThreadingHTTPServer(("127.0.0.1", PORT), handler) as httpd:
        print(f"Dashboard server listening on http://127.0.0.1:{PORT}/dashboard_looped.html", flush=True)
        httpd.serve_forever()


if __name__ == "__main__":
    main()
