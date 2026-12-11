#!/usr/bin/env python3
"""Renders a self-contained live HTML dashboard for the Looped Qwen3 MuSiQue experiment.

Reads local pulled files under ``runs/track-b/loop-exp/`` and ``logs/trackb/`` and writes
``runs/track-b/dashboard_looped.html`` (auto-refreshes every 30s).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "runs" / "track-b" / "loop-exp"
OUT = ROOT / "runs" / "track-b" / "dashboard_looped.html"


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            try:
                rows.append(json.loads(ln))
            except Exception:
                pass
    return rows


def collect_snapshot() -> dict[str, Any]:
    pipeline_status = _read_json(EXP / "pipeline_status.json")
    drive_sync = _read_json(ROOT / "logs" / "trackb" / "loop_drive_sync.json")
    cu_info = _read_json(ROOT / "logs" / "trackb" / "loop_cu_status.json")
    filter_meta = _read_json(EXP / "filter" / "rl_pool.json")
    filter_rows = _read_jsonl(EXP / "filter" / "pool.jsonl")
    filter_done = len(filter_rows)
    filter_by_hop: dict[str, Any] = {}
    for h in ("2hop", "3hop", "4hop"):
        rs = [r for r in filter_rows if r.get("hop") == h]
        t1h = sum(1 for r in rs if (r.get("spread") or 0) > 0 and 0.1 <= (r.get("mean_recall") or 0) <= 0.9)
        filter_by_hop[h] = {
            "n": len(rs),
            "mean_recall": round(sum(r.get("mean_recall", 0) for r in rs) / len(rs), 4) if rs else 0.0,
            "tier1": t1h,
            "tier1_pct": round(100 * t1h / len(rs), 1) if rs else 0.0,
        }
    filter_bins = []
    for i in range(0, len(filter_rows), 100):
        chunk = filter_rows[i : i + 100]
        if len(chunk) >= 20:
            t1c = sum(1 for r in chunk if (r.get("spread") or 0) > 0 and 0.1 <= (r.get("mean_recall") or 0) <= 0.9)
            filter_bins.append(
                [i + len(chunk), round(sum(r.get("mean_recall", 0) for r in chunk) / len(chunk), 4), round(t1c / len(chunk), 4)]
            )
    hold_path = ROOT / "logs" / "colab-looped" / "hold.log"
    hold_beat = hold_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-1] if hold_path.exists() and hold_path.stat().st_size > 0 else ""
    log_path = ROOT / "logs" / "trackb" / "looped_pipeline_tail.log"
    if not log_path.exists():
        log_path = ROOT / "logs" / "trackb" / "looped_pipeline.log"
    log_tail = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-20:] if log_path.exists() else []
    sft_summary = _read_json(EXP / "sft_data" / "summary.json")
    sft_raw_done = len(_read_jsonl(EXP / "sft_data" / "raw_candidates.jsonl"))
    if (pipeline_status or {}).get("phase") == "gen-sft":
        sft_raw_done = max(sft_raw_done, int((pipeline_status or {}).get("done_qs") or 0))
    elif sft_summary:
        sft_raw_done = max(sft_raw_done, 600)

    arms: dict[str, Any] = {}
    for arm in ("arm2-noloop", "arm3-loop"):
        d = EXP / arm
        steps = _read_jsonl(d / "steps.jsonl")
        evals = _read_jsonl(d / "evals.jsonl")
        status = _read_json(d / "status.json")
        sft_done = _read_json(d / "sft_done.json")
        cursor = _read_json(d / "cursor.json")
        best = _read_json(d / "best_checkpoint.json")
        arms[arm] = {
            "status": status,
            "sft_done": sft_done,
            "cursor_step": (cursor or {}).get("step", 0),
            "cursor_q_idx": (cursor or {}).get("next_question_idx", 0),
            "best": best,
            "steps": [
                {
                    "step": s.get("step"),
                    "recall": s.get("recall"),
                    "reward": s.get("reward"),
                    "malformed": s.get("malformed_rate"),
                    "tokens": s.get("tokens_mean"),
                    "step_s": s.get("step_s"),
                    "gpu_hours": s.get("gpu_hours"),
                    "g_in": (s.get("train") or {}).get("g_in_mean"),
                    "g_out": (s.get("train") or {}).get("g_out_mean"),
                    "rms_ratio": (s.get("train") or {}).get("rms_ratio_max"),
                }
                for s in steps
            ],
            "evals": evals,
        }

    final_report = _read_json(EXP / "final_eval" / "final_report.json")
    return {
        "generated_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "pipeline_status": pipeline_status,
        "drive_sync": drive_sync,
        "cu_info": cu_info,
        "hold_beat": hold_beat,
        "log_tail": log_tail,
        "filter": {
            "done": filter_done,
            "target": 2400,
            "selected": (filter_meta or {}).get("selected_count"),
            "tier1": sum(v["tier1"] for v in filter_by_hop.values()),
            "by_hop": filter_by_hop,
            "bins": filter_bins,
        },
        "sft_data": {"done_qs": sft_raw_done, "target_qs": 600, "summary": sft_summary},
        "arms": arms,
        "final_report": final_report,
    }


HTML = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <meta http-equiv="refresh" content="30" />
  <title>Looped Qwen3 — MuSiQue Live Dashboard</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0f172a; color: #e2e8f0; margin: 24px; }
    h1, h2, h3 { color: #f8fafc; margin-top: 18px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin: 16px 0; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; }
    .label { font-size: 12px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; }
    .val { font-size: 22px; font-weight: 700; margin-top: 4px; color: #38bdf8; }
    .sub { font-size: 12px; color: #cbd5e1; margin-top: 4px; }
    table { width: 100%; border-collapse: collapse; margin: 12px 0; background: #1e293b; border-radius: 8px; overflow: hidden; }
    th, td { padding: 8px 10px; border-bottom: 1px solid #334155; text-align: left; font-size: 13px; }
    th { background: #0b1220; color: #94a3b8; }
    svg { background: #1e293b; border: 1px solid #334155; border-radius: 10px; width: 100%; max-width: 960px; height: 240px; }
    .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; background: #0369a1; color: #fff; }
  </style>
</head>
<body>
  <h1>Looped Qwen3-4B (Layers 8–27, Hybrid Gate) — Live Experiment Dashboard</h1>
  <div id="app">Loading...</div>
  <script>
    const DATA = __SNAPSHOT_JSON__;
    const fmt = (v, d=4) => (v === null || v === undefined) ? "—" : Number(v).toFixed(d);
    const pct = (v) => (v === null || v === undefined) ? "—" : (Number(v) * 100).toFixed(2) + "%";

    function lineChart(seriesList, title, yMin=0, yMax=1) {
      const W = 900, H = 220, P = 42;
      const allX = seriesList.flatMap(s => s.pts.map(p => p[0]));
      const maxX = Math.max(10, ...allX);
      const sx = x => P + (x / maxX) * (W - 2*P);
      const sy = y => H - P - ((Math.max(yMin, Math.min(yMax, y)) - yMin) / (yMax - yMin || 1)) * (H - 2*P);
      let paths = "";
      let legend = "";
      seriesList.forEach((s, idx) => {
        if (!s.pts.length) return;
        const d = s.pts.map((p, i) => (i ? "L" : "M") + sx(p[0]).toFixed(1) + "," + sy(p[1]).toFixed(1)).join(" ");
        paths += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.2" />`;
        s.pts.forEach(p => { paths += `<circle cx="${sx(p[0]).toFixed(1)}" cy="${sy(p[1]).toFixed(1)}" r="3" fill="${s.color}" />`; });
        legend += `<text x="${P + idx*170}" y="18" fill="${s.color}" font-size="12" font-weight="600">■ ${s.name}</text>`;
      });
      let grid = "";
      for (let i = 0; i <= 4; i++) {
        const yv = yMin + (i/4)*(yMax - yMin);
        const yy = sy(yv);
        grid += `<line x1="${P}" y1="${yy}" x2="${W-P}" y2="${yy}" stroke="#334155" stroke-dasharray="3,3" />`;
        grid += `<text x="6" y="${yy+4}" fill="#94a3b8" font-size="11">${yv.toFixed(2)}</text>`;
      }
      return `<h3>${title}</h3><svg viewBox="0 0 ${W} ${H}">${grid}${paths}${legend}</svg>`;
    }

    const ps = DATA.pipeline_status || {};
    const a2 = DATA.arms["arm2-noloop"] || {};
    const a3 = DATA.arms["arm3-loop"] || {};
    const cu = DATA.cu_info || {};

    let html = `<div class="grid">
      <div class="card"><div class="label">Current Phase</div><div class="val">${ps.phase || "initializing"}</div><div class="sub">Updated: ${ps.updated_utc || DATA.generated_utc}</div></div>
      <div class="card"><div class="label">Arm 2 (Non-Looped)</div><div class="val">${a2.cursor_step || 0} / 100</div><div class="sub">GPU h: ${(a2.status||{}).gpu_hours ?? 0} | Q cursor: ${a2.cursor_q_idx || 0}</div></div>
      <div class="card"><div class="label">Arm 3 (Looped + Gate)</div><div class="val">${a3.cursor_step || 0} / 100</div><div class="sub">GPU h: ${(a3.status||{}).gpu_hours ?? 0} | Q cursor: ${a3.cursor_q_idx || 0}</div></div>
      <div class="card"><div class="label">Filter / SFT Demos</div><div class="val">${DATA.filter.done}/${DATA.filter.target} | ${DATA.sft_data.done_qs}/${DATA.sft_data.target_qs}</div><div class="sub">RL pool: ${DATA.filter.selected ?? "pending"} | SFT convs: ${(DATA.sft_data.summary||{}).verified_conversations ?? "pending"}</div></div>
      <div class="card"><div class="label">Colab CU & Drive Sync</div><div class="val">${cu.balance ?? "—"} CU</div><div class="sub">Sync: ${(DATA.drive_sync||{}).synced_utc || "—"}</div></div>
      <div class="card"><div class="label">GPU Keep-Alive Heartbeat</div><div class="val" style="font-size:14px;font-family:monospace">${DATA.hold_beat || "—"}</div><div class="sub">Refreshed: ${DATA.generated_utc}</div></div>
    </div>`;

    if (DATA.filter && DATA.filter.done > 0) {
      const fb = DATA.filter.by_hop || {};
      const quotas = {"2hop": 240, "3hop": 480, "4hop": 480};
      html += `<h2>Phase 1: Filter RL Pool (${DATA.filter.done} / ${DATA.filter.target} — Tier-1: ${DATA.filter.tier1} / ${DATA.filter.done})</h2>`;
      html += `<table><tr><th>Hop</th><th>Scored</th><th>Mean Recall@10</th><th>Tier-1 Count</th><th>Tier-1 %</th><th>Target RL Quota</th></tr>`;
      ["2hop","3hop","4hop"].forEach(h => {
        const x = fb[h] || {};
        html += `<tr><td><b>${h}</b></td><td>${x.n || 0}</td><td><b>${pct(x.mean_recall)}</b></td><td>${x.tier1 || 0}</td><td>${fmt(x.tier1_pct,1)}%</td><td>${quotas[h]}</td></tr>`;
      });
      html += `</table>`;
      if ((DATA.filter.bins || []).length >= 2) {
        html += lineChart([
          { name: "Rolling 100-Q Recall@10", color: "#38bdf8", pts: DATA.filter.bins.map(b => [b[0], b[1]]) },
          { name: "Rolling 100-Q Tier-1 Share", color: "#34d399", pts: DATA.filter.bins.map(b => [b[0], b[2]]) },
        ], "Phase 1 Rolling Recall@10 & Tier-1 Signal (100-Q bins)", 0, 1);
      }
    }

    html += lineChart([
      { name: "Arm 2 train recall", color: "#38bdf8", pts: (a2.steps||[]).filter(s => s.recall!=null).map(s => [s.step, s.recall]) },
      { name: "Arm 3 train recall", color: "#f97316", pts: (a3.steps||[]).filter(s => s.recall!=null).map(s => [s.step, s.recall]) },
    ], "RL Training Step Recall@10 (steps 1 → 100)");

    html += lineChart([
      { name: "Arm 2 dev (p1)", color: "#38bdf8", pts: (a2.evals||[]).filter(e => e.num_passes===1).map(e => [e.step, e.recall]) },
      { name: "Arm 3 dev (p1)", color: "#a78bfa", pts: (a3.evals||[]).filter(e => e.num_passes===1).map(e => [e.step, e.recall]) },
      { name: "Arm 3 dev (p2)", color: "#34d399", pts: (a3.evals||[]).filter(e => e.num_passes===2).map(e => [e.step, e.recall]) },
      { name: "Arm 3 dev (p3)", color: "#f97316", pts: (a3.evals||[]).filter(e => e.num_passes===3).map(e => [e.step, e.recall]) },
    ], "Dev-Selection Set (150 MuSiQue Qs) Recall@10 vs Step");

    html += lineChart([
      { name: "Arm 3 g_in mean", color: "#22d3ee", pts: (a3.steps||[]).filter(s => s.g_in!=null).map(s => [s.step, s.g_in]) },
      { name: "Arm 3 g_out mean", color: "#fb7185", pts: (a3.steps||[]).filter(s => s.g_out!=null).map(s => [s.step, s.g_out]) },
    ], "Arm 3 Hybrid Gate Activations (g_in / g_out)", 0, 1);

    const allEvals = [
      ...(a2.evals||[]).map(e => ({arm: "arm2-noloop", ...e})),
      ...(a3.evals||[]).map(e => ({arm: "arm3-loop", ...e})),
    ];
    if (allEvals.length) {
      html += `<h2>Checkpoint Dev-Select Evaluations (150 Qs)</h2><table><tr><th>Arm</th><th>Step</th><th>Passes</th><th>Recall@10</th><th>Full Cov</th><th>2-hop</th><th>3-hop</th><th>4-hop</th><th>Malformed</th><th>GPU h</th></tr>`;
      allEvals.forEach(e => {
        const bh = e.by_hop_recall || {};
        html += `<tr><td>${e.arm}</td><td>${e.step}</td><td>${e.num_passes}</td><td><b>${pct(e.recall)}</b></td><td>${pct(e.full_coverage)}</td><td>${pct(bh["2hop"])}</td><td>${pct(bh["3hop"])}</td><td>${pct(bh["4hop"])}</td><td>${pct(e.malformed_rate)}</td><td>${fmt(e.gpu_hours,2)}</td></tr>`;
      });
      html += `</table>`;
    }

    if (DATA.final_report && DATA.final_report.musique_reserved) {
      html += `<h2>Final Reserved MuSiQue Evaluation (2,061 Qs)</h2><table><tr><th>Condition</th><th>Recall@10 (95% CI)</th><th>Full Coverage</th><th>Answer EM</th><th>Answer F1</th><th>2-hop R@10</th><th>3-hop R@10</th><th>4-hop R@10</th><th>Calls</th><th>Tokens</th></tr>`;
      Object.entries(DATA.final_report.musique_reserved).forEach(([k, v]) => {
        const o = v.overall || {};
        const bh = v.by_hop || {};
        const r = o.recall_at_10 || {};
        html += `<tr><td><b>${k}</b></td><td><b>${pct(r.mean)}</b> [${pct(r.ci_low)}, ${pct(r.ci_high)}]</td><td>${pct((o.full_coverage||{}).mean)}</td><td>${pct((o.answer_em||{}).mean)}</td><td>${pct((o.answer_f1||{}).mean)}</td><td>${pct(((bh["2hop"]||{}).recall_at_10||{}).mean)}</td><td>${pct(((bh["3hop"]||{}).recall_at_10||{}).mean)}</td><td>${pct(((bh["4hop"]||{}).recall_at_10||{}).mean)}</td><td>${fmt(o.search_calls_mean,2)}</td><td>${fmt(o.tokens_mean,0)}</td></tr>`;
      });
      html += `</table>`;
    }

    if ((DATA.log_tail || []).length) {
      const esc = s => String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
      html += `<h2>Live Pipeline Log (last 20 lines)</h2><pre style="background:#0b1220;border:1px solid #334155;border-radius:10px;padding:12px;overflow-x:auto;font-size:12px;color:#cbd5e1">${DATA.log_tail.map(esc).join("\n")}</pre>`;
    }

    document.getElementById("app").innerHTML = html;
  </script>
</body>
</html>
"""


def render() -> Path:
    snap = collect_snapshot()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(HTML.replace("__SNAPSHOT_JSON__", json.dumps(snap)), encoding="utf-8")
    return OUT


if __name__ == "__main__":
    p = render()
    print(f"rendered {p}")
