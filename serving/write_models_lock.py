"""Record pinned artifact identities (repo, revision, file, size, sha256) in serving/models.lock.

Derived artifacts (GGUFs built locally from a pinned safetensors revision) cannot be checked
against the Hub; their source files are verified instead (`--verify-source ROLE`, run by the fetch
script before conversion) and the lock records the local file's hash with the build recipe."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ARTIFACTS = [
    {
        "role": "tsearch",
        "repo": "t-tech/T-Search-GGUF",
        "revision": "5e5a39987b20533c6bf09ca10d3c0c6e81eae067",
        "file": "T-Search-Q5_K_M.gguf",
        "path": "models/T-Search-Q5_K_M.gguf",
    },
    {
        "role": "coordinator",
        "repo": "unsloth/Qwen3-4B-Instruct-2507-GGUF",
        "revision": "a06e946bb6b655725eafa393f4a9745d460374c9",
        "file": "Qwen3-4B-Instruct-2507-Q8_0.gguf",
        "path": "models/Qwen3-4B-Instruct-2507-Q8_0.gguf",
    },
    {
        "role": "snippet_tokenizer",
        "repo": "t-tech/T-Search",
        "revision": "bf0b272e0f69921ec39040807336602758448099",
        "file": "tokenizer.json",
        "path": "models/tsearch-tokenizer.json",
    },
]

DERIVED = [
    {
        "role": "searchswarm",
        "repo": "SearchSwarm/SearchSwarm-30B-A3B",
        "revision": "3d9b3b649d89bf6ef901ef0a0b7a9b97e990cb22",
        "file": "SearchSwarm-30B-A3B-Q5_K_M.gguf",
        "path": "models/SearchSwarm-30B-A3B-Q5_K_M.gguf",
        "source_dir": "models/hf/SearchSwarm-30B-A3B",
        "build": "llama.cpp b12521 convert_hf_to_gguf.py --outtype bf16, then llama-quantize Q5_K_M",
    },
    {
        "role": "wideseek",
        "repo": "WideSeek-R1/WideSeek-R1-4b",
        "revision": "e32921455e24cfb2f57d85160b5254ce057eda7e",
        "file": "WideSeek-R1-4B-Q8_0.gguf",
        "path": "models/WideSeek-R1-4B-Q8_0.gguf",
        "source_dir": "models/hf/WideSeek-R1-4b",
        "build": "llama.cpp b12521 convert_hf_to_gguf.py --outtype bf16, then llama-quantize Q8_0",
    },
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def paths_info(repo: str, revision: str, files: list[str]) -> dict[str, dict[str, object]]:
    url = f"https://huggingface.co/api/models/{repo}/paths-info/{revision}"
    body = urllib.parse.urlencode([("paths", f) for f in files] + [("expand", "true")]).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data=body), timeout=60) as r:
        return {info["path"]: info for info in json.load(r)}


def upstream(art: dict[str, str]) -> dict[str, object]:
    """Size and sha256 that the Hub publishes for the pinned revision (LFS oid for large files)."""
    info = paths_info(art["repo"], art["revision"], [art["file"]])[art["file"]]
    lfs = info.get("lfs")
    return {"size": info["size"], "sha256": lfs["oid"] if lfs else None}


def verify_source(art: dict[str, str]) -> None:
    """Check every downloaded source file against the Hub (LFS sha256, or git blob sha1 for small
    files) and write verified.json next to them; it outlives the shards deleted after quantizing."""
    src = ROOT / art["source_dir"]
    names = sorted(p.name for p in src.iterdir() if p.is_file() and not p.name.endswith(".done") and p.name != "verified.json")
    hub = paths_info(art["repo"], art["revision"], names)
    files = {}
    for name in names:
        path, info = src / name, hub.get(name)
        if info is None or info["size"] != path.stat().st_size:
            raise SystemExit(f"{path}: not in {art['repo']}@{art['revision']} or size differs ({info})")
        lfs = info.get("lfs")
        if lfs and lfs["oid"] != (digest := sha256(path)):
            raise SystemExit(f"{path}: sha256 {digest} != hub {lfs['oid']}")
        if not lfs and info["oid"] != git_blob_sha1(path):
            raise SystemExit(f"{path}: git blob sha1 differs from hub {info['oid']}")
        files[name] = {"size": info["size"], "sha256": lfs["oid"] if lfs else sha256(path)}
        print(f"verified {name}")
    record = {"repo": art["repo"], "revision": art["revision"], "files": files, "verified_against_hub": True}
    (src / "verified.json").write_text(json.dumps(record, indent=2) + "\n")


def derived_entry(art: dict[str, str], known: dict[str, dict[str, object]]) -> dict[str, object] | None:
    path, cached = ROOT / art["path"], known.get(art["path"])
    if not path.exists():
        if cached:
            print(f"{art['role']:18s} {art['path']} missing locally; keeping the recorded entry")
        return cached
    verified = ROOT / art["source_dir"] / "verified.json"
    source = json.loads(verified.read_text()) if verified.exists() else (cached or {}).get("source")
    if not source:
        raise SystemExit(f"{art['path']}: source files were never verified (python3 {sys.argv[0]} --verify-source {art['role']})")
    size = path.stat().st_size
    digest = cached["sha256"] if cached and cached.get("size") == size else sha256(path)
    print(f"{art['role']:18s} {digest}  {art['path']}")
    fields = {k: v for k, v in art.items() if k != "source_dir"}
    return {**fields, "size": size, "sha256": digest, "verified_against_hub": False, "source": source}


def main() -> None:
    if sys.argv[1:2] == ["--verify-source"]:
        verify_source(next(a for a in DERIVED if a["role"] == sys.argv[2]))
        return
    lock_path = ROOT / "serving" / "models.lock"
    previous = json.loads(lock_path.read_text()) if lock_path.exists() else {}
    known = {a["path"]: a for a in previous.get("artifacts", [])}
    out = []
    for art in ARTIFACTS:
        path = ROOT / art["path"]
        size = path.stat().st_size
        cached = known.get(art["path"])
        digest = cached["sha256"] if cached and cached.get("size") == size else sha256(path)
        expected = upstream(art)
        if expected["size"] != size or (expected["sha256"] and expected["sha256"] != digest):
            raise SystemExit(f"{art['path']}: does not match {art['repo']}@{art['revision']} ({expected})")
        out.append({**art, "size": size, "sha256": digest, "verified_against_hub": expected["sha256"] is not None})
        print(f"{art['role']:18s} {digest}  {art['path']}")
    out += [entry for art in DERIVED if (entry := derived_entry(art, known))]
    version = subprocess.run(
        [str(ROOT / "tools/llama.cpp/llama-server"), "--version"], capture_output=True, text=True
    )
    llama = (version.stdout + version.stderr).strip().splitlines()
    lock = {"llama_cpp": {"release": "b12521", "version": llama}, "artifacts": out}
    lock_path.write_text(json.dumps(lock, indent=2) + "\n")


if __name__ == "__main__":
    main()
