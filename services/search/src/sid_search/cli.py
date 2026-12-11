"""sid-search: serve corpora and prepare frozen indexes.

    sid-search serve
    sid-search prepare-scifact     # BEIR SciFact zip -> JsonCollection -> Lucene index + registry
    sid-search prepare-bcp         # official BrowseComp-Plus BM25 index (pinned revision) + registry
    sid-search prepare-wiki18      # Pyserini prebuilt wikipedia-dpr-100w BM25 index (pinned md5) + registry
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import zipfile
from collections.abc import Iterator
from pathlib import Path

import httpx

from .backend import LuceneBackend
from .config import REPO_ROOT, SearchSettings, load_config
from .registry import registry_sha256, write_registry

SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
BCP_INDEX_REPO = "Tevatron/browsecomp-plus-indexes"
BCP_INDEX_REV = "b3f37f70c33829eb09d04784a54277a31871fd63"

# Track B corpus: the 2018-12-20 Wikipedia dump in DPR's 100-word passages (21,015,324 passages),
# as the Pyserini catalog (castorini/pyserini@367560b) lists it. Prepared identically on the local
# host and on the GPU host; `data/wiki18/identity.json` must match on both (see docs/track-b/README.md).
WIKI18_URL = (
    "https://rgw.cs.uwaterloo.ca/pyserini/indexes/lucene/"
    "lucene-inverted.wikipedia-dpr-100w.20260508.deb4c7b.tar"
)
WIKI18_MD5 = "1ef94a97f2ac418577d1e6a9ecf44806"
WIKI18_SIZE = 11078635520
WIKI18_DOCS = 21015324


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
    tmp.replace(dest)
    return dest


def ensure_scifact_raw(data_dir: Path) -> Path:
    raw = data_dir / "raw"
    if not (raw / "scifact" / "corpus.jsonl").exists():
        z = download(SCIFACT_URL, raw / "scifact.zip")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(raw)
    return raw / "scifact"


def prepare_scifact(corpus_id: str = "scifact-v1") -> None:
    spec = load_config(SearchSettings().config_path).corpora[corpus_id]
    data_dir = spec.index_path.parent
    src = ensure_scifact_raw(data_dir)
    collection = data_dir / "collection"
    collection.mkdir(parents=True, exist_ok=True)
    with (src / "corpus.jsonl").open() as fin, (collection / "docs.jsonl").open("w") as fout:
        for line in fin:
            doc = json.loads(line)
            contents = f"{doc.get('title', '').strip()}\n{doc.get('text', '').strip()}".strip()
            fout.write(json.dumps({"id": doc["_id"], "contents": contents}) + "\n")
    if not spec.index_path.exists():
        subprocess.run(
            [
                sys.executable, "-m", "pyserini.index.lucene",
                "--collection", "JsonCollection",
                "--input", str(collection),
                "--index", str(spec.index_path),
                "--generator", "DefaultLuceneDocumentGenerator",
                "--threads", "4",
                "--storeRaw",
            ],
            check=True,
        )  # fmt: skip
    build_registry(corpus_id)


def prepare_bcp(corpus_id: str = "bcp-v1") -> None:
    spec = load_config(SearchSettings().config_path).corpora[corpus_id]
    api = f"https://huggingface.co/api/datasets/{BCP_INDEX_REPO}/tree/{BCP_INDEX_REV}/bm25"
    files = [f for f in httpx.get(api, timeout=60.0).json() if f["type"] == "file"]
    for f in files:
        name = Path(f["path"]).name
        dest = spec.index_path / name
        if dest.exists() and dest.stat().st_size == f["size"]:
            continue
        print(f"downloading {f['path']} ({f['size'] / 1e9:.2f} GB)", flush=True)
        dest.unlink(missing_ok=True)
        download(f"https://huggingface.co/datasets/{BCP_INDEX_REPO}/resolve/{BCP_INDEX_REV}/{f['path']}", dest)
    build_registry(corpus_id)


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def download_resumable(url: str, dest: Path, size: int) -> Path:
    """Large downloads continue from the ``.part`` file with an HTTP Range request."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    while (have := tmp.stat().st_size if tmp.exists() else 0) < size:
        headers = {"Range": f"bytes={have}-"} if have else {}
        print(f"downloading {url} from byte {have} of {size}", flush=True)
        with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=120.0) as r:
            r.raise_for_status()
            if have and r.status_code != 206:
                have = 0
            with tmp.open("ab" if have else "wb") as f:
                for chunk in r.iter_bytes(1 << 22):
                    f.write(chunk)
    tmp.replace(dest)
    return dest


def prepare_wiki18(corpus_id: str = "wiki18-v1", keep_tar: bool = False) -> None:
    spec = load_config(SearchSettings().config_path).corpora[corpus_id]
    data_dir = spec.index_path.parent
    if not any(spec.index_path.glob("segments_*")):
        tar = download_resumable(WIKI18_URL, data_dir / "raw" / Path(WIKI18_URL).name, WIKI18_SIZE)
        got = md5sum(tar)
        if got != WIKI18_MD5:
            raise SystemExit(f"{tar}: md5 {got}, expected {WIKI18_MD5}; delete it and rerun")
        staging = data_dir / "raw" / "extract"
        shutil.rmtree(staging, ignore_errors=True)
        with tarfile.open(tar) as tf:
            tf.extractall(staging, filter="data")
        (inner,) = [p for p in staging.iterdir() if p.is_dir()]
        shutil.rmtree(spec.index_path, ignore_errors=True)
        inner.replace(spec.index_path)
        shutil.rmtree(staging, ignore_errors=True)
        if not keep_tar:
            tar.unlink()
    backend = LuceneBackend(spec.index_path, spec.contents_field)
    if backend.doc_count != WIKI18_DOCS:
        raise SystemExit(f"{corpus_id}: {backend.doc_count} docs, expected {WIKI18_DOCS}")
    titles_path = data_dir / "titles.tsv"
    if not spec.registry.exists() or not titles_path.exists():
        print(f"{corpus_id}: writing the registry and title map ({WIKI18_DOCS} passages; takes a while)", flush=True)
        titles: dict[str, list[list[int]]] = {}
        write_registry(spec.registry, _tap_titles(backend.iter_docs(), titles))
        write_titles(titles_path, titles)
    write_identity(corpus_id)


def passage_title(text: str) -> str | None:
    head = text.partition("\n")[0]
    return head[1:-1].strip() if len(head) >= 2 and head.startswith('"') and head.endswith('"') else None


def _tap_titles(docs: Iterator[tuple[str, str]], out: dict[str, list[list[int]]]) -> Iterator[tuple[str, str]]:
    """Collects title -> passage-id ranges while the registry pass reads every passage once
    (an article's passages have consecutive ids)."""
    for doc_id, text in docs:
        title = passage_title(text)
        if title is not None and doc_id.isdigit():
            i, ranges = int(doc_id), out.setdefault(title, [])
            if ranges and ranges[-1][1] == i - 1:
                ranges[-1][1] = i
            else:
                ranges.append([i, i])
        yield doc_id, text


def write_titles(path: Path, titles: dict[str, list[list[int]]]) -> None:
    """``title<TAB>a-b[,c-d]`` per article; sid-eval maps supporting-fact titles to gold passages with it."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for title in sorted(titles):
            spans = ",".join(f"{a}-{b}" for a, b in titles[title])
            f.write(f"{title.replace(chr(9), ' ')}\t{spans}\n")
    tmp.replace(path)


def write_identity(corpus_id: str) -> Path:
    """The corpus identity both machines compare before any Track B number is trusted."""
    spec = load_config(SearchSettings().config_path).corpora[corpus_id]
    backend = LuceneBackend(spec.index_path, spec.contents_field)
    ident = {
        "corpus_id": corpus_id,
        "version": spec.version,
        "doc_count": backend.doc_count,
        "index_fingerprint": backend.fingerprint,
        "registry_sha256": registry_sha256(spec.registry),
    }
    if (titles := spec.index_path.parent / "titles.tsv").exists():
        ident["titles_sha256"] = registry_sha256(titles)
    path = spec.index_path.parent / "identity.json"
    path.write_text(json.dumps(ident, indent=2) + "\n")
    print(json.dumps(ident, indent=2))
    return path


def build_registry(corpus_id: str) -> None:
    spec = load_config(SearchSettings().config_path).corpora[corpus_id]
    backend = LuceneBackend(spec.index_path, spec.contents_field)
    n = write_registry(spec.registry, backend.iter_docs())
    print(f"{corpus_id}: registry with {n} docs at {spec.registry.relative_to(REPO_ROOT)}")


def musique_doc_id(title: str, text: str) -> str:
    """Canonical deterministic doc ID for a MuSiQue paragraph."""
    payload = f"{title.strip()}\n{text.strip()}".encode("utf-8")
    return "mq-" + hashlib.sha256(payload).hexdigest()[:16]


def prepare_musique(corpus_id: str = "musique-v1", raw_dir: Path | None = None) -> None:
    """Build the dedicated fixed MuSiQue-Ans v1.0 BM25 Lucene index (exact gold paragraph IDs)."""
    spec = load_config(SearchSettings().config_path).corpora[corpus_id]
    data_dir = spec.index_path.parent
    src_dir = raw_dir or (REPO_ROOT / "data" / "open" / "raw" / "musique")
    files = [src_dir / "musique_ans_v1.0_train.jsonl", src_dir / "musique_ans_v1.0_dev.jsonl"]
    for p in files:
        if not p.exists():
            raise SystemExit(f"missing MuSiQue raw file: {p}")

    docs: dict[str, str] = {}
    for path in files:
        with path.open(encoding="utf-8") as fin:
            for line in fin:
                row = json.loads(line)
                for para in row.get("paragraphs") or []:
                    title = str(para.get("title") or "").strip()
                    body = str(para.get("paragraph_text") or "").strip()
                    doc_id = musique_doc_id(title, body)
                    if doc_id not in docs:
                        docs[doc_id] = f'"{title}"\n{body}'.strip() if title else body

    collection = data_dir / "collection"
    collection.mkdir(parents=True, exist_ok=True)
    docs_path = collection / "docs.jsonl"
    tmp = docs_path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fout:
        for doc_id in sorted(docs):
            fout.write(json.dumps({"id": doc_id, "contents": docs[doc_id]}, ensure_ascii=False) + "\n")
    tmp.replace(docs_path)

    if not any(spec.index_path.glob("segments_*")):
        spec.index_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                sys.executable, "-m", "pyserini.index.lucene",
                "--collection", "JsonCollection",
                "--input", str(collection),
                "--index", str(spec.index_path),
                "--generator", "DefaultLuceneDocumentGenerator",
                "--threads", "8",
                "--storeRaw",
            ],
            check=True,
        )  # fmt: skip
    build_registry(corpus_id)
    write_identity(corpus_id)


def main() -> None:
    parser = argparse.ArgumentParser(prog="sid-search")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("serve")
    sub.add_parser("prepare-scifact")
    sub.add_parser("prepare-bcp")
    wiki = sub.add_parser("prepare-wiki18")
    wiki.add_argument("--keep-tar", action="store_true", help="keep the 11 GB download after extracting it")
    sub.add_parser("prepare-musique")
    reg = sub.add_parser("build-registry")
    reg.add_argument("corpus_id")
    ident = sub.add_parser("identity", help="print and write data/<corpus>/identity.json")
    ident.add_argument("corpus_id")
    args = parser.parse_args()
    if args.cmd == "serve":
        from .app import serve

        serve()
    elif args.cmd == "prepare-scifact":
        prepare_scifact()
    elif args.cmd == "prepare-bcp":
        prepare_bcp()
    elif args.cmd == "prepare-wiki18":
        prepare_wiki18(keep_tar=args.keep_tar)
    elif args.cmd == "prepare-musique":
        prepare_musique()
    elif args.cmd == "build-registry":
        build_registry(args.corpus_id)
    elif args.cmd == "identity":
        write_identity(args.corpus_id)


if __name__ == "__main__":
    main()
