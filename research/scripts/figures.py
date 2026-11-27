"""Paper figures from research/records/*.json; matplotlib stays out of the eval venv.

    uv run --no-project --with matplotlib python research/scripts/figures.py [experiment ...]

Writes research/paper/figures/<exp>_quality.png (Recall@10 and nDCG@10 with 95% CIs per variant),
<exp>_cost.png (Recall@10 vs tokens per query) and <exp>_paired_<a>_vs_<b>.png (per-query scatter for
each Recall@10 comparison between two variants of the same experiment).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"


def quality(rec: dict) -> Path | None:
    rows = [r for r in rec["results"] if r["recall10"] is not None]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(max(4, 1.2 * len(rows)), 3.2))
    width = 0.38
    for i, (key, label) in enumerate((("recall10", "Recall@10"), ("ndcg10", "nDCG@10"))):
        xs = [j + (i - 0.5) * width for j in range(len(rows))]
        ys = [r[key] or 0.0 for r in rows]
        err = [[y - (r[f"{key}_ci"] or [y, y])[0] for y, r in zip(ys, rows)],
               [(r[f"{key}_ci"] or [y, y])[1] - y for y, r in zip(ys, rows)]]  # fmt: skip
        ax.bar(xs, ys, width, yerr=err, capsize=3, label=label)
    ax.set_xticks(range(len(rows)), [f"{r['variant']}\n(n={r['n_present']})" for r in rows])
    ax.set_ylim(0, 1)
    ax.set_title(f"{rec['id']}: quality with 95% CIs")
    ax.legend(frameon=False)
    return save(fig, f"{rec['id']}_quality.png")


def cost(rec: dict) -> Path | None:
    pts = []
    for r in rec["results"]:
        prompt, completion = r["cost"].get("mean_prompt_tokens"), r["cost"].get("mean_completion_tokens")
        if r["recall10"] is not None and prompt is not None:
            pts.append((r["variant"], (prompt + (completion or 0)) / 1e6, r["recall10"]))
    if not pts:
        return None
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for name, x, y in pts:
        ax.scatter(x, y)
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_xlabel("tokens per query (millions)")
    ax.set_ylabel("Recall@10")
    ax.set_title(f"{rec['id']}: quality vs tokens")
    return save(fig, f"{rec['id']}_cost.png")


def paired(rec: dict) -> list[Path]:
    by = {}
    for q in rec["per_query"]:
        by.setdefault(q["variant"], {})[q["qid"]] = q["recall10"]
    out = []
    for c in rec["comparisons"]:
        if c["metric"] != "recall@10" or c["a"] not in by or c["b"] not in by:
            continue
        qids = sorted(set(by[c["a"]]) & set(by[c["b"]]))
        fig, ax = plt.subplots(figsize=(3.4, 3.4))
        ax.scatter([by[c["b"]][q] for q in qids], [by[c["a"]][q] for q in qids], alpha=0.7)
        ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
        ax.set_xlabel(f"{c['b']} Recall@10")
        ax.set_ylabel(f"{c['a']} Recall@10")
        ax.set_title(f"{c['a']} vs {c['b']} (n={len(qids)}, diff {c['diff']:+.3f})", fontsize=9)
        safe = f"{c['a']}_vs_{c['b']}".replace(":", "-")
        out.append(save(fig, f"{rec['id']}_paired_{safe}.png"))
    return out


def save(fig: plt.Figure, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main(ids: list[str]) -> None:
    paths = sorted((ROOT / "records").glob("*.json"))
    for p in paths:
        rec = json.loads(p.read_text())
        if ids and rec["id"] not in ids:
            continue
        for fig in [quality(rec), cost(rec), *paired(rec)]:
            if fig:
                print(fig)


if __name__ == "__main__":
    main(sys.argv[1:])
