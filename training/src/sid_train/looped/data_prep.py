"""Audited, strictly disjoint dataset preparation for the Looped Qwen3 MuSiQue experiment.

Prepares under ``data/eval/musique-loop/``:
  - ``train_sft.jsonl``       (600 MuSiQue train Qs: 200 each of 2/3/4-hop, disjoint from RL/dev/eval)
  - ``train_rl_cand.jsonl``   (2,400 MuSiQue train Qs: 600 2-hop, 900 3-hop, 900 4-hop, disjoint from SFT/dev/eval)
  - ``dev_select.jsonl``      (150 unused MuSiQue dev Qs: 50 each of 2/3/4-hop, disjoint from opendev & eval)
  - ``eval_reserved.jsonl``   (all remaining unused MuSiQue dev Qs, ~2,067, disjoint from opendev & dev_select)
  - ``2wiki_eval.jsonl``      (unused 2WikiMultihopQA validation Qs from opendev/dev500:101-500 + extra aligned if available)
  - ``manifest.json``         (counts, hop distributions, sha256 digests, leakage audit — zero question/answer text)

Every MuSiQue record carries exact canonical supporting paragraph IDs matching ``musique-v1``
(``mq-<sha256(title + '\\n' + text)[:16]>``) plus gold answer + answer aliases for EM/F1 evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
RAW_MUSIQUE_DIR = REPO_ROOT / "data" / "open" / "raw" / "musique"
EVAL_DIR = REPO_ROOT / "data" / "eval"
OUT_DIR = EVAL_DIR / "musique-loop"
SEED = 20261201


def musique_doc_id(title: str, text: str) -> str:
    payload = f"{title.strip()}\n{text.strip()}".encode("utf-8")
    return "mq-" + hashlib.sha256(payload).hexdigest()[:16]


def norm_question(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def hop_bucket(raw_id: str, n_supporting: int) -> str:
    prefix = raw_id.split("__", 1)[0]
    if prefix.startswith("2hop"):
        return "2hop"
    if prefix.startswith("3hop"):
        return "3hop"
    if prefix.startswith("4hop"):
        return "4hop"
    return f"{n_supporting}hop"


def _load_prior_used_qids_and_texts() -> tuple[set[str], set[str], dict[str, int]]:
    """Audit all prior MuSiQue usage in opendev (incl. ckpt100), opentrain, and R0 pool."""
    used_dev_ids: set[str] = set()
    used_dev_norms: set[str] = set()
    stats: dict[str, int] = {}

    opendev_q = EVAL_DIR / "opendev" / "queries.jsonl"
    if opendev_q.exists():
        n = 0
        for line in opendev_q.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            qid = str(row.get("qid") or row.get("query_id") or "")
            if qid.startswith("musique-"):
                used_dev_ids.add(qid.removeprefix("musique-"))
                used_dev_norms.add(norm_question(str(row.get("query") or row.get("text") or "")))
                n += 1
        stats["opendev_musique_excluded"] = n

    ckpt100_path = REPO_ROOT / "configs" / "slices" / "opendev.json"
    if ckpt100_path.exists():
        sl = json.loads(ckpt100_path.read_text(encoding="utf-8"))
        c100 = (sl.get("slices") or {}).get("ckpt100") or []
        mus_c100 = [q for q in c100 if str(q).startswith("musique-")]
        for q in mus_c100:
            used_dev_ids.add(str(q).removeprefix("musique-"))
        stats["ckpt100_musique_excluded"] = len(mus_c100)

    opentrain_q = EVAL_DIR / "opentrain" / "queries.jsonl"
    if opentrain_q.exists():
        n_tr = sum(
            1
            for line in opentrain_q.read_text(encoding="utf-8").splitlines()
            if line.strip() and str(json.loads(line).get("qid") or "").startswith("musique-")
        )
        stats["opentrain_musique_audited"] = n_tr

    return used_dev_ids, used_dev_norms, stats


def _parse_musique_file(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("answerable", True):
                continue
            raw_id = str(r["id"])
            gold_ids: list[str] = []
            for p in r.get("paragraphs") or []:
                if p.get("is_supporting"):
                    did = musique_doc_id(str(p.get("title") or ""), str(p.get("paragraph_text") or ""))
                    if did not in gold_ids:
                        gold_ids.append(did)
            if not gold_ids:
                continue
            ans = str(r.get("answer") or "").strip()
            aliases = [str(a).strip() for a in (r.get("answer_aliases") or []) if str(a).strip()]
            all_answers = list(dict.fromkeys([a for a in (ans, *aliases) if a]))
            rows.append(
                {
                    "qid": f"musique-{raw_id}",
                    "raw_id": raw_id,
                    "source": "musique",
                    "hop": hop_bucket(raw_id, len(gold_ids)),
                    "n_supporting": len(gold_ids),
                    "question": str(r["question"]).strip(),
                    "answers": all_answers,
                    "qrels": {did: 1 for did in gold_ids},
                }
            )
    return rows


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fout:
        for r in rows:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)
    return _sha256_file(path)


def _sample_by_hop(
    pool: list[dict[str, Any]],
    quotas: dict[str, int],
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_hop: dict[str, list[dict[str, Any]]] = {}
    for row in pool:
        by_hop.setdefault(row["hop"], []).append(row)
    picked: list[dict[str, Any]] = []
    picked_ids: set[str] = set()
    for hop, q in sorted(quotas.items()):
        bucket = list(by_hop.get(hop, []))
        rng.shuffle(bucket)
        take = bucket[:q]
        if len(take) < q:
            raise ValueError(f"Not enough {hop} questions: requested {q}, available {len(bucket)}")
        picked.extend(take)
        picked_ids.update(r["qid"] for r in take)
    rng.shuffle(picked)
    remaining = [r for r in pool if r["qid"] not in picked_ids]
    return picked, remaining


def _prepare_2wiki_reserved() -> list[dict[str, Any]]:
    """Use unused opendev 2Wiki questions (outside ckpt100) aligned to wiki18-v1, plus raw answers."""
    opendev_dir = EVAL_DIR / "opendev"
    ckpt100_path = REPO_ROOT / "configs" / "slices" / "opendev.json"
    if not (opendev_dir / "queries.jsonl").exists() or not ckpt100_path.exists():
        return []
    sl = json.loads(ckpt100_path.read_text(encoding="utf-8"))
    c100 = set((sl.get("slices") or {}).get("ckpt100") or [])

    qrels: dict[str, dict[str, int]] = {}
    for line in (opendev_dir / "qrels.txt").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 4 and int(parts[3]) > 0:
            qrels.setdefault(parts[0], {})[parts[2]] = int(parts[3])

    # Load gold answers from raw 2wiki validation parquet if pyarrow is available
    answers_by_id: dict[str, list[str]] = {}
    raw_2wiki = REPO_ROOT / "data" / "open" / "raw" / "2wiki" / "data" / "validation-00000-of-00001.parquet"
    if raw_2wiki.exists():
        try:
            import pyarrow.parquet as pq

            tbl = pq.read_table(raw_2wiki, columns=["id", "answer"])
            for r in tbl.to_pylist():
                ans = str(r.get("answer") or "").strip()
                if ans:
                    answers_by_id[f"2wiki-{r['id']}"] = [ans]
        except Exception:
            pass

    rows: list[dict[str, Any]] = []
    for line in (opendev_dir / "queries.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        qid = str(r.get("qid") or r.get("query_id") or "")
        if not qid.startswith("2wiki-") or qid in c100 or qid not in qrels:
            continue
        rows.append(
            {
                "qid": qid,
                "raw_id": qid.removeprefix("2wiki-"),
                "source": "2wiki",
                "hop": f"{len(qrels[qid])}hop",
                "n_supporting": len(qrels[qid]),
                "question": str(r.get("query") or r.get("text") or "").strip(),
                "answers": answers_by_id.get(qid, []),
                "qrels": qrels[qid],
            }
        )
    return rows


def build_splits(out_dir: Path = OUT_DIR, seed: int = SEED) -> dict[str, Any]:
    rng = random.Random(seed)
    train_all = _parse_musique_file(RAW_MUSIQUE_DIR / "musique_ans_v1.0_train.jsonl")
    dev_all = _parse_musique_file(RAW_MUSIQUE_DIR / "musique_ans_v1.0_dev.jsonl")
    used_dev_ids, used_dev_norms, audit_stats = _load_prior_used_qids_and_texts()

    # 1. Exclude all prior opendev/ckpt100 dev questions from MuSiQue dev (by ID AND normalized text)
    unused_dev = [
        r
        for r in dev_all
        if r["raw_id"] not in used_dev_ids and norm_question(r["question"]) not in used_dev_norms
    ]
    # Deduplicate normalized question texts inside unused_dev
    seen_dev_norms: set[str] = set()
    dedup_dev: list[dict[str, Any]] = []
    for r in unused_dev:
        nq = norm_question(r["question"])
        if nq in seen_dev_norms:
            continue
        seen_dev_norms.add(nq)
        dedup_dev.append(r)

    # 2. Split unused MuSiQue dev into dev_select (150: 50/50/50) and eval_reserved (all remaining!)
    dev_select, eval_reserved = _sample_by_hop(dedup_dev, {"2hop": 50, "3hop": 50, "4hop": 50}, rng)

    # 3. Exclude any train question whose ID or normalized text collides with ANY dev question
    all_dev_ids = {r["raw_id"] for r in dev_all} | used_dev_ids
    all_dev_norms = {norm_question(r["question"]) for r in dev_all} | used_dev_norms
    clean_train = [
        r
        for r in train_all
        if r["raw_id"] not in all_dev_ids and norm_question(r["question"]) not in all_dev_norms
    ]
    seen_tr_norms: set[str] = set()
    dedup_train: list[dict[str, Any]] = []
    for r in clean_train:
        nq = norm_question(r["question"])
        if nq in seen_tr_norms:
            continue
        seen_tr_norms.add(nq)
        dedup_train.append(r)

    # 4. Disjoint SFT train (600: 200/200/200) and RL candidate pool (2,400: 600 2-hop, 900 3-hop, 900 4-hop)
    train_sft, rem_train = _sample_by_hop(dedup_train, {"2hop": 200, "3hop": 200, "4hop": 200}, rng)
    train_rl_cand, _ = _sample_by_hop(rem_train, {"2hop": 600, "3hop": 900, "4hop": 900}, rng)

    # 5. Strict zero-overlap assertions across ALL splits (IDs and normalized texts)
    splits_map = {
        "train_sft": train_sft,
        "train_rl_cand": train_rl_cand,
        "dev_select": dev_select,
        "eval_reserved": eval_reserved,
    }
    split_names = list(splits_map)
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a_name, b_name = split_names[i], split_names[j]
            a_ids = {r["qid"] for r in splits_map[a_name]}
            b_ids = {r["qid"] for r in splits_map[b_name]}
            assert not (a_ids & b_ids), f"QID overlap between {a_name} and {b_name}"
            a_txt = {norm_question(r["question"]) for r in splits_map[a_name]}
            b_txt = {norm_question(r["question"]) for r in splits_map[b_name]}
            assert not (a_txt & b_txt), f"Question text overlap between {a_name} and {b_name}"

    twiki_eval = _prepare_2wiki_reserved()

    out_dir.mkdir(parents=True, exist_ok=True)
    files_manifest: dict[str, Any] = {}
    for name, rows in (*splits_map.items(), ("2wiki_eval", twiki_eval)):
        p = out_dir / f"{name}.jsonl"
        sha = _write_jsonl(p, rows)
        files_manifest[name] = {
            "file": p.name,
            "count": len(rows),
            "hops": dict(sorted(Counter(r["hop"] for r in rows).items())),
            "corpus": "wiki18-v1" if name == "2wiki_eval" else "musique-v1",
            "sha256": sha,
        }

    manifest = {
        "seed": seed,
        "corpus": "musique-v1",
        "secondary_corpus": "wiki18-v1",
        "audit": {
            **audit_stats,
            "raw_musique_train": len(train_all),
            "raw_musique_dev": len(dev_all),
            "unused_dedup_dev": len(dedup_dev),
            "clean_dedup_train": len(dedup_train),
            "zero_overlap_verified": True,
        },
        "splits": files_manifest,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare audited disjoint MuSiQue + 2Wiki splits for Looped Qwen3.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    manifest = build_splits(out_dir=args.out_dir, seed=args.seed)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
