"""Check the local model files and llama.cpp build against serving/models.lock (offline).

Sizes are checked every time; a file's sha256 is recomputed only when its size or mtime changed
since the last successful check (T-Search alone is 25 GB).
"""

from __future__ import annotations

import json
import subprocess

from write_models_lock import ROOT, sha256

STAMP = ROOT / "logs" / ".models-verified.json"


def main() -> None:
    lock = json.loads((ROOT / "serving" / "models.lock").read_text())
    stamp = json.loads(STAMP.read_text()) if STAMP.exists() else {}
    bad = []
    for art in lock["artifacts"]:
        path = ROOT / art["path"]
        if not path.exists():
            bad.append(f"{art['path']}: missing")
            continue
        st = path.stat()
        if st.st_size != art["size"]:
            bad.append(f"{art['path']}: size {st.st_size} != {art['size']}")
            continue
        key = f"{st.st_size}:{st.st_mtime_ns}:{art['sha256']}"
        if stamp.get(art["path"]) != key:
            if sha256(path) != art["sha256"]:
                bad.append(f"{art['path']}: sha256 differs from models.lock")
                continue
            stamp[art["path"]] = key
    version = subprocess.run(
        [str(ROOT / "tools/llama.cpp/llama-server"), "--version"], capture_output=True, text=True
    )
    if (version.stdout + version.stderr).strip().splitlines() != lock["llama_cpp"]["version"]:
        bad.append("tools/llama.cpp/llama-server: version differs from models.lock")
    STAMP.parent.mkdir(parents=True, exist_ok=True)
    STAMP.write_text(json.dumps(stamp, indent=2) + "\n")
    if bad:
        raise SystemExit("\n".join(bad))
    print("models and llama.cpp match serving/models.lock")


if __name__ == "__main__":
    main()
