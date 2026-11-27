#!/usr/bin/env python3
"""Generate publication-quality figures for the AgenticSearch whitepaper.

Reads directly from tracked `research/records/track-b-*.json` files so every
chart is 100% reproducible from git.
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
    "r2b": "#0F766E",       # deep teal (winner)
    "r2a": "#2563EB",       # crisp blue
    "r2c": "#D97706",       # warm amber
    "r2s": "#7C3AED",       # violet (single-agent RL)
    "r2s_multi": "#9333EA", # deeper purple (single-agent RL + parallel RRF)
    "base": "#64748B",      # slate grey
    "ablation": "#0D9488",  # lighter teal (weight-matched R2b ablation)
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
    fig, ax = plt.subplots(figsize=(9.8, 5.2), dpi=220)
    style_axes(ax)

    r0_map = by_tag(r0)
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
    ax.plot(x, y, marker="o", linewidth=2.5, markersize=6.5, color=COLORS["r2b"],
            label="R2b: Decentralised Forking Only (TB-nomsg)")
    ax.annotate("R2b peak 0.613\n(step 60, 3.2 GPU h)", xy=(60, 0.6125), xytext=(39, 0.650),
                fontsize=8.3, fontweight="bold", color=COLORS["r2b"],
                arrowprops=dict(arrowstyle="->", color=COLORS["r2b"], lw=1.2))
    ax.annotate("Prune dip\n(0.08 forks)", xy=(40, 0.4825), xytext=(22, 0.325),
                fontsize=8, color=COLORS["r2b"],
                arrowprops=dict(arrowstyle="->", color=COLORS["r2b"], lw=1.0, alpha=0.85))

    # R2s (single-agent RL — complete 0..100)
    x, y = series(r2s, "TB-single")
    ax.plot(x, y, marker="D", linewidth=2.4, markersize=6.2, color=COLORS["r2s"],
            label="R2s: Single-Agent RL (TB-single, 2.5 GPU h)")
    ax.annotate("R2s peak 0.564\n(step 80, 2.0 GPU h)", xy=(80, 0.5642), xytext=(72, 0.642),
                fontsize=8.2, fontweight="bold", color=COLORS["r2s"],
                arrowprops=dict(arrowstyle="->", color=COLORS["r2s"], lw=1.15))

    # R2a (swarm + messaging)
    x, y = series(r2a, "TB-swarm")
    ax.plot(x, y, marker="s", linewidth=2.0, markersize=5.8, color=COLORS["r2a"], alpha=0.88,
            label="R2a: Decentralised Swarm + Messaging (TB-swarm)")
    ax.text(101.5, 0.5542, "R2s@100 Solo (0.554)", va="center", ha="left", fontsize=8.2, color=COLORS["r2s"])
    ax.text(101.5, 0.6025, "R2b@100 Fork (0.603)", va="center", ha="left", fontsize=8.2, fontweight="bold", color=COLORS["r2b"])
    ax.text(101.5, 0.4850, "R2a / R2c@100 (~0.485)", va="center", ha="left", fontsize=8.1, color="#475569")

    # R2c (central coordinator)
    x, y = series(r2c, "TB-coord")
    ax.plot(x, y, marker="^", linewidth=2.1, markersize=6.2, color=COLORS["r2c"],
            label="R2c: Trained Central Coordinator (TB-coord, 3+1)")
    ax.annotate("R2c peak 0.510\n(step 80)", xy=(80, 0.5100), xytext=(69, 0.438),
                fontsize=8.1, fontweight="bold", color=COLORS["r2c"],
                arrowprops=dict(arrowstyle="->", color=COLORS["r2c"], lw=1.1))

    ax.set_xlim(-2, 102)
    ax.set_ylim(0.18, 0.71)
    ax.set_xlabel("GRPO Training Step (8 questions × 4 attempts = 32 episodes/step)", fontsize=10, color="#1E293B", labelpad=8)
    ax.set_ylabel("Recall@10 on Held-Out opendev ckpt100 (n = 100)", fontsize=10, color="#1E293B", labelpad=8)
    ax.set_title("Qwen3-4B Multi-Hop Retrieval Learning Curves Across All 4 RL Arms (T = 0.7)",
                 fontsize=11.5, fontweight="bold", color="#0F172A", pad=12)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.4)

    plt.subplots_adjust(right=0.73, top=0.90, bottom=0.13, left=0.09)
    fig.savefig(OUT / "fig1_learning_curves.png", dpi=220)
    plt.close(fig)


def make_fig2_architecture_comparison(r0: dict, r2a: dict, r2b: dict, r2c: dict, r2s: dict) -> None:
    r0m, r2am, r2bm, r2cm, r2sm = map(by_tag, (r0, r2a, r2b, r2c, r2s))

    entries = [
        ("Qwen Single\nUntrained\n(1 agent)", r0m["ref-TB-single"]["recall10"], r0m["ref-TB-single"]["ndcg10"], COLORS["base"]),
        ("Qwen 4× Width\nUntrained\n(4 agents)", r0m["ref-TB-width"]["recall10"], r0m["ref-TB-width"]["ndcg10"], COLORS["base"]),
        ("Coordinator\nUntrained\n(2.6 agents)", r0m["ref-TB-coord"]["recall10"], r0m["ref-TB-coord"]["ndcg10"], COLORS["base"]),
        ("R2c: Trained\nCoordinator\n(step 80, 3.0 ag)", r2cm["step0080"]["recall10"], r2cm["step0080"]["ndcg10"], COLORS["r2c"]),
        ("R2a: Swarm +\nMessaging\n(step 80, 3.8 ag)", r2am["step0080"]["recall10"], r2am["step0080"]["ndcg10"], COLORS["r2a"]),
        ("R2s: Single\nAgent RL\n(step 80, 1 ag)", r2sm["step0080"]["recall10"], r2sm["step0080"]["ndcg10"], COLORS["r2s"]),
        ("R2s: Trained\n3× Width RRF\n(step 80, 3 ag)", r2sm["extra-ckpt100-TB-width3-a3-s0080-t0.7-r0"]["recall10"],
         r2sm["extra-ckpt100-TB-width3-a3-s0080-t0.7-r0"]["ndcg10"], COLORS["r2s_multi"]),
        ("R2s: Trained\n4× Width RRF\n(step 80, 4 ag)", r2sm["extra-ckpt100-TB-width-a4-s0080-t0.7-r0"]["recall10"],
         r2sm["extra-ckpt100-TB-width-a4-s0080-t0.7-r0"]["ndcg10"], COLORS["r2s_multi"]),
        ("R2b@60 Fixed\n3× Width\n(fork off)", r2bm["extra-ckpt100-TB-width3-a3-s0060-t0.7-r0"]["recall10"],
         r2bm["extra-ckpt100-TB-width3-a3-s0060-t0.7-r0"]["ndcg10"], COLORS["ablation"]),
        ("R2b: Forking\nOnly (Winner)\n(step 60, 3.0 ag)", r2bm["step0060"]["recall10"], r2bm["step0060"]["ndcg10"], COLORS["r2b"]),
    ]

    fig, ax = plt.subplots(figsize=(11.6, 5.2), dpi=220)
    style_axes(ax)

    idx = np.arange(len(entries))
    w = 0.37

    for i, (label, rec, ndcg, col) in enumerate(entries):
        ax.bar(i - w / 2, rec, width=w, color=col, alpha=0.92, edgecolor="white", linewidth=0.6)
        ax.bar(i + w / 2, ndcg, width=w, color=col, alpha=0.42, edgecolor=col, linewidth=0.9)
        ax.text(i - w / 2, rec + 0.011, f"{rec:.3f}", ha="center", va="bottom",
                fontsize=7.9, fontweight="bold", color="#0F172A")
        ax.text(i + w / 2, ndcg + 0.011, f"{ndcg:.3f}", ha="center", va="bottom",
                fontsize=7.5, color="#475569")

    ax.set_xticks(idx)
    ax.set_xticklabels([e[0] for e in entries], fontsize=8.0)
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("Score on Held-Out opendev ckpt100 (n = 100)", fontsize=10, color="#1E293B")
    ax.set_title("Final Peak Recall@10 (Solid) & nDCG@10 (Light) Across All Qwen3-4B Architectures",
                 fontsize=11.5, fontweight="bold", color="#0F172A", pad=12)

    p_rec = mpatches.Patch(facecolor="#334155", alpha=0.92, label="Recall@10 (primary metric)")
    p_ndcg = mpatches.Patch(facecolor="#334155", alpha=0.40, edgecolor="#334155", label="nDCG@10 (ranking quality)")
    ax.legend(handles=[p_rec, p_ndcg], loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.8)

    plt.tight_layout()
    fig.savefig(OUT / "fig2_architecture_comparison.png", dpi=220)
    plt.close(fig)


def make_fig3_dataset_and_efficiency(r0: dict, r2a: dict, r2b: dict, r2c: dict, r2s: dict) -> None:
    r0m, r2am, r2bm, r2cm, r2sm = map(by_tag, (r0, r2a, r2b, r2c, r2s))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9), dpi=220)
    style_axes(ax1)
    style_axes(ax2)

    # Panel A: Per-dataset Recall@10
    datasets = [("2wiki", "2WikiMultiHopQA\n(n=27)"), ("hotpot", "HotpotQA\n(n=29)"), ("musique", "MuSiQue 2–4 hop\n(n=44)")]
    models = [
        ("Untrained Single", r0m["ref-TB-single"], COLORS["base"]),
        ("R2c@80 (Coord)", r2cm["step0080"], COLORS["r2c"]),
        ("R2a@80 (Swarm+Msg)", r2am["step0080"], COLORS["r2a"]),
        ("R2s@80 (Single RL)", r2sm["step0080"], COLORS["r2s"]),
        ("R2s@80 (3× RRF)", r2sm["extra-ckpt100-TB-width3-a3-s0080-t0.7-r0"], COLORS["r2s_multi"]),
        ("R2b@60 (Fork Only)", r2bm["step0060"], COLORS["r2b"]),
    ]

    x = np.arange(len(datasets))
    bw = 0.132
    for m_idx, (m_label, row, col) in enumerate(models):
        vals = [row["recall_by_source"][k] for k, _ in datasets]
        offset = (m_idx - (len(models) - 1) / 2) * bw
        ax1.bar(x + offset, vals, width=bw, label=m_label, color=col, alpha=0.92, edgecolor="white", linewidth=0.45)
        for xi, v in zip(x + offset, vals):
            ax1.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.7, color="#1E293B", rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels([d[1] for d in datasets], fontsize=9)
    ax1.set_ylim(0, 0.96)
    ax1.set_ylabel("Recall@10", fontsize=9.8, color="#1E293B")
    ax1.set_title("A. Per-Dataset Recall@10 Breakdown", fontsize=10.8, fontweight="bold", color="#0F172A", pad=10)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.4)

    # Panel B: Quality vs. Token Cost Frontier
    pts = [
        ("Single Untrained", r0m["ref-TB-single"], COLORS["base"], "o", (8, -12)),
        ("Width-4 Untrained", r0m["ref-TB-width"], COLORS["base"], "s", (8, -10)),
        ("Coord Untrained", r0m["ref-TB-coord"], COLORS["base"], "^", (8, -10)),
        ("R2c@80 (Coord)", r2cm["step0080"], COLORS["r2c"], "^", (8, -12)),
        ("R2s@80 Solo (Efficiency Best)", r2sm["step0080"], COLORS["r2s"], "D", (8, 9)),
        ("R2b@60 Solo (fork off)", r2bm["extra-ckpt100-TB-single-a1-s0060-t0.7-r0"], COLORS["ablation"], "o", (8, -6)),
        ("R2b@100 (Fork Only)", r2bm["step0100"], COLORS["r2b"], "o", (-68, 12)),
        ("R2s@80 3× RRF", r2sm["extra-ckpt100-TB-width3-a3-s0080-t0.7-r0"], COLORS["r2s_multi"], "s", (-46, -18)),
        ("R2s@80 4× RRF", r2sm["extra-ckpt100-TB-width-a4-s0080-t0.7-r0"], COLORS["r2s_multi"], "s", (-76, -3)),
        ("R2a@80 (Swarm+Msg)", r2am["step0080"], COLORS["r2a"], "s", (-64, -18)),
        ("R2b@60 (Quality Winner)", r2bm["step0060"], COLORS["r2b"], "*", (-72, 14)),
    ]

    ax2.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    for label, row, col, mk, (dx, dy) in pts:
        tk = row["tokens_mean"] / 1000.0
        rc = row["recall10"]
        sz = 165 if mk == "*" else 72
        ax2.scatter(tk, rc, s=sz, color=col, marker=mk, edgecolor="white", linewidth=0.9, zorder=4)
        ax2.annotate(label, xy=(tk, rc), xytext=(dx, dy), textcoords="offset points",
                     fontsize=7.6, color="#1E293B",
                     fontweight="bold" if ("Winner" in label or "Efficiency" in label) else "normal")

    # Pareto frontier: Single Untrained -> R2s@80 Solo -> R2b@100 -> R2b@60
    pareto = [
        r0m["ref-TB-single"],
        r2sm["step0080"],
        r2bm["step0100"],
        r2bm["step0060"],
    ]
    ax2.plot([p["tokens_mean"] / 1000.0 for p in pareto], [p["recall10"] for p in pareto],
             linestyle="--", color="#0F766E", alpha=0.55, linewidth=1.4, zorder=2, label="Pareto Efficiency Frontier")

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
