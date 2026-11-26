#!/usr/bin/env python3
"""Generate publication-quality figures for the AgenticSearch whitepaper.

Reads directly from tracked `research/records/track-b-*.json` files so every
chart is reproducible from git and easy to regenerate once in-progress runs
(R2s single-agent RL and tb-r2s@best multi-agent width runs) finish.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / "research" / "records"
OUT = ROOT / "whitepaper" / "figures"

# Clean, accessible colorblind-friendly palette
COLORS = {
    "r2b": "#0F766E",      # deep teal (winner)
    "r2a": "#2563EB",      # crisp blue
    "r2c": "#D97706",      # warm amber
    "r2s": "#7C3AED",      # violet (in progress)
    "base": "#64748B",     # slate grey
    "ablation": "#0D9488", # lighter teal
    "placeholder": "#CBD5E1",
}


def load_record(name: str) -> dict:
    return json.loads((RECORDS / f"{name}.json").read_text())


def by_tag(rec: dict) -> dict[str, dict]:
    return {e["tag"]: e for e in rec["evals"]}


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors="#334155", labelsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)


def make_fig1_learning_curves(r0: dict, r2a: dict, r2b: dict, r2c: dict, r2s: dict) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=220)
    style_axes(ax)

    r0_map = by_tag(r0)
    # Untrained horizontal reference lines
    refs = [
        ("Untrained Coordinator (TB-coord)", r0_map["ref-TB-coord"]["recall10"], "#D97706", ":"),
        ("Untrained 4x Width (TB-width)", r0_map["ref-TB-width"]["recall10"], "#475569", "--"),
        ("Untrained Single Agent (TB-single)", r0_map["ref-TB-single"]["recall10"], "#94A3B8", "-."),
    ]
    for label, val, col, ls in refs:
        ax.axhline(val, color=col, linestyle=ls, linewidth=1.25, alpha=0.7)
        ax.text(101.5, val, f"{label} ({val:.3f})", va="center", ha="left", fontsize=8.2, color=col)

    def series(rec: dict, variant: str) -> tuple[list[int], list[float]]:
        pts = [
            (e["step"], e["recall10"])
            for e in rec["evals"]
            if e["variant"] == variant and not e["tag"].startswith("extra-")
        ]
        pts.sort(key=lambda x: x[0])
        return [p[0] for p in pts], [p[1] for p in pts]

    # R2b (forking only, no messaging)
    x, y = series(r2b, "TB-nomsg")
    ax.plot(x, y, marker="o", linewidth=2.5, markersize=6.5, color=COLORS["r2b"], label="R2b: Decentralised Forking Only (TB-nomsg)")
    ax.annotate("Peak 0.613\n(step 60, 3.2 GPU h)", xy=(60, 0.6125), xytext=(42, 0.648),
                fontsize=8.4, fontweight="bold", color=COLORS["r2b"],
                arrowprops=dict(arrowstyle="->", color=COLORS["r2b"], lw=1.2))
    ax.annotate("Prune dip\n(0.08 forks)", xy=(40, 0.4825), xytext=(23, 0.325),
                fontsize=8, color=COLORS["r2b"],
                arrowprops=dict(arrowstyle="->", color=COLORS["r2b"], lw=1.0, alpha=0.85))

    # R2a (swarm + messaging)
    x, y = series(r2a, "TB-swarm")
    ax.plot(x, y, marker="s", linewidth=2.2, markersize=6, color=COLORS["r2a"], label="R2a: Decentralised Swarm + Messaging (TB-swarm)")
    ax.annotate("R2a peak 0.562\n(step 80)", xy=(80, 0.5617), xytext=(72, 0.640),
                fontsize=8.3, fontweight="bold", color=COLORS["r2a"],
                arrowprops=dict(arrowstyle="->", color=COLORS["r2a"], lw=1.1))

    # R2c (central coordinator)
    x, y = series(r2c, "TB-coord")
    ax.plot(x, y, marker="^", linewidth=2.2, markersize=6.5, color=COLORS["r2c"], label="R2c: Trained Central Coordinator (TB-coord, 3+1)")
    ax.annotate("R2c peak 0.510\n(step 80)", xy=(80, 0.5100), xytext=(69, 0.440),
                fontsize=8.2, fontweight="bold", color=COLORS["r2c"],
                arrowprops=dict(arrowstyle="->", color=COLORS["r2c"], lw=1.1))

    # R2s (single-agent RL — underway)
    x, y = series(r2s, "TB-single")
    ax.plot(x, y, marker="D", linewidth=2.4, markersize=6.5, color=COLORS["r2s"],
            label="R2s: Single-Agent RL (TB-single, underway)")
    if x and max(x) < 100:
        ax.plot([x[-1], 100], [y[-1], y[-1]], linestyle=":", linewidth=1.8, color=COLORS["r2s"], alpha=0.65)
        ax.text(101.5, y[-1], "R2s steps 80–100 [underway]", ha="left", va="center",
                fontsize=8.2, style="italic", color=COLORS["r2s"])

    ax.set_xlim(-2, 102)
    ax.set_ylim(0.18, 0.71)
    ax.set_xlabel("GRPO Training Step (8 questions × 4 attempts = 32 episodes/step)", fontsize=10, color="#1E293B", labelpad=8)
    ax.set_ylabel("Recall@10 on Held-Out opendev ckpt100 (n = 100)", fontsize=10, color="#1E293B", labelpad=8)
    ax.set_title("Qwen3-4B Multi-Hop Retrieval Learning Curves Across Architectures (T = 0.7)",
                 fontsize=11.5, fontweight="bold", color="#0F172A", pad=12)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.6)

    plt.subplots_adjust(right=0.73, top=0.90, bottom=0.13, left=0.09)
    fig.savefig(OUT / "fig1_learning_curves.png", dpi=220)
    plt.close(fig)


def make_fig2_architecture_comparison(r0: dict, r2a: dict, r2b: dict, r2c: dict, r2s: dict) -> None:
    r0m, r2am, r2bm, r2cm, r2sm = map(by_tag, (r0, r2a, r2b, r2c, r2s))

    entries = [
        ("Qwen Single\nUntrained\n(1 agent)", r0m["ref-TB-single"]["recall10"], r0m["ref-TB-single"]["ndcg10"], COLORS["base"], False),
        ("Qwen 4× Width\nUntrained\n(4 agents)", r0m["ref-TB-width"]["recall10"], r0m["ref-TB-width"]["ndcg10"], COLORS["base"], False),
        ("Coordinator\nUntrained\n(2.6 agents)", r0m["ref-TB-coord"]["recall10"], r0m["ref-TB-coord"]["ndcg10"], COLORS["base"], False),
        ("R2c: Trained\nCoordinator\n(step 80, 3.0 ag)", r2cm["step0080"]["recall10"], r2cm["step0080"]["ndcg10"], COLORS["r2c"], False),
        ("R2a: Swarm +\nMessaging\n(step 80, 3.8 ag)", r2am["step0080"]["recall10"], r2am["step0080"]["ndcg10"], COLORS["r2a"], False),
        ("R2b: Forking\nOnly (Peak)\n(step 60, 3.0 ag)", r2bm["step0060"]["recall10"], r2bm["step0060"]["ndcg10"], COLORS["r2b"], False),
        ("R2b@60 Fixed\nWidth n=3\n(no fork)", r2bm["extra-ckpt100-TB-width3-a3-s0060-t0.7-r0"]["recall10"],
         r2bm["extra-ckpt100-TB-width3-a3-s0060-t0.7-r0"]["ndcg10"], COLORS["ablation"], False),
        ("R2s: Single\nRL (step 60*)\n(1 agent)", r2sm["step0060"]["recall10"], r2sm["step0060"]["ndcg10"], COLORS["r2s"], False),
        ("R2s@best\nSingle Final\n[TBD]", 0.0, 0.0, COLORS["placeholder"], True),
        ("R2s@best\nMulti n=3,4\n[TBD]", 0.0, 0.0, COLORS["placeholder"], True),
    ]

    fig, ax = plt.subplots(figsize=(11.2, 5.2), dpi=220)
    style_axes(ax)

    idx = np.arange(len(entries))
    w = 0.37

    for i, (label, rec, ndcg, col, is_tbd) in enumerate(entries):
        if is_tbd:
            ax.bar(i, 0.62, width=0.68, color="#F1F5F9", edgecolor="#94A3B8", linestyle="--", linewidth=1.2)
            ax.text(i, 0.31, "Run\nUnderway\n(TBD)", ha="center", va="center", fontsize=8.3,
                    color="#64748B", style="italic", fontweight="bold")
        else:
            b1 = ax.bar(i - w / 2, rec, width=w, color=col, alpha=0.92, edgecolor="white", linewidth=0.6)
            b2 = ax.bar(i + w / 2, ndcg, width=w, color=col, alpha=0.45, edgecolor=col, linewidth=0.9)
            ax.text(i - w / 2, rec + 0.011, f"{rec:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F172A")
            ax.text(i + w / 2, ndcg + 0.011, f"{ndcg:.3f}", ha="center", va="bottom", fontsize=7.5, color="#475569")

    ax.set_xticks(idx)
    ax.set_xticklabels([e[0] for e in entries], fontsize=8.1)
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("Score on Held-Out opendev ckpt100 (n = 100)", fontsize=10, color="#1E293B")
    ax.set_title("Peak Recall@10 (Solid) & nDCG@10 (Light) Across Qwen3-4B Architectures",
                 fontsize=11.5, fontweight="bold", color="#0F172A", pad=12)

    p_rec = mpatches.Patch(facecolor="#334155", alpha=0.92, label="Recall@10 (primary metric)")
    p_ndcg = mpatches.Patch(facecolor="#334155", alpha=0.40, edgecolor="#334155", label="nDCG@10 (ranking quality)")
    p_tbd = mpatches.Patch(facecolor="#F1F5F9", edgecolor="#94A3B8", linestyle="--", label="Pending final run (*R2s shown at step 60 interim)")
    ax.legend(handles=[p_rec, p_ndcg, p_tbd], loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(OUT / "fig2_architecture_comparison.png", dpi=220)
    plt.close(fig)


def make_fig3_dataset_and_efficiency(r0: dict, r2a: dict, r2b: dict, r2c: dict, r2s: dict) -> None:
    r0m, r2am, r2bm, r2cm, r2sm = map(by_tag, (r0, r2a, r2b, r2c, r2s))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=220)
    style_axes(ax1)
    style_axes(ax2)

    # Panel A: Per-dataset Recall@10
    datasets = [("2wiki", "2WikiMultiHopQA\n(n=27)"), ("hotpot", "HotpotQA\n(n=29)"), ("musique", "MuSiQue 2–4 hop\n(n=44)")]
    models = [
        ("Untrained Single", r0m["ref-TB-single"], COLORS["base"]),
        ("R2c@80 (Coord)", r2cm["step0080"], COLORS["r2c"]),
        ("R2s@60* (Single RL)", r2sm["step0060"], COLORS["r2s"]),
        ("R2a@80 (Swarm+Msg)", r2am["step0080"], COLORS["r2a"]),
        ("R2b@60 (Fork Only)", r2bm["step0060"], COLORS["r2b"]),
    ]

    x = np.arange(len(datasets))
    bw = 0.155
    for m_idx, (m_label, row, col) in enumerate(models):
        vals = [row["recall_by_source"][k] for k, _ in datasets]
        offset = (m_idx - (len(models) - 1) / 2) * bw
        ax1.bar(x + offset, vals, width=bw, label=m_label, color=col, alpha=0.92, edgecolor="white", linewidth=0.5)
        for xi, v in zip(x + offset, vals):
            ax1.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, color="#1E293B", rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels([d[1] for d in datasets], fontsize=9)
    ax1.set_ylim(0, 0.96)
    ax1.set_ylabel("Recall@10", fontsize=9.8, color="#1E293B")
    ax1.set_title("A. Per-Dataset Recall@10 Breakdown", fontsize=10.8, fontweight="bold", color="#0F172A", pad=10)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.8)

    # Panel B: Quality vs. Token Cost Frontier
    pts = [
        ("Single Untrained", r0m["ref-TB-single"], COLORS["base"], "o", (8, -12)),
        ("Width-4 Untrained", r0m["ref-TB-width"], COLORS["base"], "s", (8, -10)),
        ("Coord Untrained", r0m["ref-TB-coord"], COLORS["base"], "^", (8, -10)),
        ("R2c@80 (Coord)", r2cm["step0080"], COLORS["r2c"], "^", (8, -11)),
        ("R2s@60* (Single RL)", r2sm["step0060"], COLORS["r2s"], "D", (8, 9)),
        ("R2b@60 Solo (no fork)", r2bm["extra-ckpt100-TB-single-a1-s0060-t0.7-r0"], COLORS["ablation"], "o", (8, -5)),
        ("R2b@100 (Fork Only)", r2bm["step0100"], COLORS["r2b"], "o", (-68, 12)),
        ("R2b@60 Width-3", r2bm["extra-ckpt100-TB-width3-a3-s0060-t0.7-r0"], COLORS["ablation"], "s", (-16, -18)),
        ("R2a@80 (Swarm+Msg)", r2am["step0080"], COLORS["r2a"], "s", (-64, -18)),
        ("R2b@60 (Fork Peak)", r2bm["step0060"], COLORS["r2b"], "*", (-58, 14)),
    ]

    ax2.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    for label, row, col, mk, (dx, dy) in pts:
        tk = row["tokens_mean"] / 1000.0
        rc = row["recall10"]
        sz = 160 if mk == "*" else 70
        ax2.scatter(tk, rc, s=sz, color=col, marker=mk, edgecolor="white", linewidth=0.9, zorder=4)
        ax2.annotate(label, xy=(tk, rc), xytext=(dx, dy), textcoords="offset points",
                     fontsize=7.8, color="#1E293B", fontweight="bold" if "Peak" in label or "R2s" in label else "normal")

    # Pareto frontier line: Single Untrained -> R2s@60* -> R2b@100 -> R2b@60
    pareto = [
        r0m["ref-TB-single"],
        r2sm["step0060"],
        r2bm["step0100"],
        r2bm["step0060"],
    ]
    ax2.plot([p["tokens_mean"] / 1000.0 for p in pareto], [p["recall10"] for p in pareto],
             linestyle="--", color="#0F766E", alpha=0.5, linewidth=1.3, zorder=2, label="Observed Efficiency Frontier")

    ax2.set_xlim(3, 70)
    ax2.set_ylim(0.20, 0.69)
    ax2.set_xlabel("Mean Total Tokens per Query (thousands)", fontsize=9.8, color="#1E293B")
    ax2.set_ylabel("Recall@10", fontsize=9.8, color="#1E293B")
    ax2.set_title("B. Retrieval Quality vs. Inference Token Cost", fontsize=10.8, fontweight="bold", color="#0F172A", pad=10)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.0)

    plt.tight_layout()
    fig.savefig(OUT / "fig3_dataset_and_efficiency.png", dpi=220)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    r0 = load_record("track-b-r0")
    r2a = load_record("track-b-r2a")
    r2b = load_record("track-b-r2b")
    r2c = load_record("track-b-r2c")
    r2s = load_record("track-b-r2s")

    make_fig1_learning_curves(r0, r2a, r2b, r2c, r2s)
    make_fig2_architecture_comparison(r0, r2a, r2b, r2c, r2s)
    make_fig3_dataset_and_efficiency(r0, r2a, r2b, r2c, r2s)
    print(f"Wrote figures to {OUT}")


if __name__ == "__main__":
    main()
