#!/usr/bin/env python3
"""Builds a self-contained Track B live visual trend HTML dashboard from local runs/track-b/ files.

100% read-only against local pulled files (never touches or interrupts the remote GPU VM).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "track-b"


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
    out: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            try:
                out.append(json.loads(ln))
            except Exception:
                pass
    return out


def collect_snapshot() -> dict[str, Any]:
    smoke = _read_json(RUNS / "smoke" / "smoke.json")
    r0_dir = RUNS / "r0"
    r0_pool = _read_jsonl(r0_dir / "pool.jsonl")
    r0_filtered = _read_json(r0_dir / "filtered_pool.json")
    r0_checks = _read_json(r0_dir / "checks.json")
    r0_temp = _read_json(r0_dir / "eval_temperature.json")
    r0_evals = _read_jsonl(r0_dir / "evals.jsonl")
    r0_clock = _read_json(r0_dir / "clock.json")

    # Running R0 pool recall/pass-rate summary
    pool_examined = len(r0_pool)
    pool_kept_so_far = 0
    pool_mean_recall = None
    if r0_pool:
        all_recalls = [x for r in r0_pool for x in (r.get("recalls") or [])]
        if all_recalls:
            pool_mean_recall = round(sum(all_recalls) / len(all_recalls), 4)
        for r in r0_pool:
            recs = r.get("recalls") or []
            if recs:
                rate = sum(1 for x in recs if x >= 0.5) / len(recs)
                if 0.1 <= rate <= 0.9:
                    pool_kept_so_far += 1

    r1_warm = _read_json(RUNS / "r1" / "warmstart.json")
    r1_eps = len(_read_jsonl(RUNS / "r1" / "episodes.jsonl"))

    arms_data: dict[str, Any] = {}
    for arm in ("r2a", "r2b", "r2c"):
        d = RUNS / arm
        steps = _read_jsonl(d / "steps.jsonl")
        evals = _read_jsonl(d / "evals.jsonl")
        status = _read_json(d / "status.json")
        if steps or evals or status:
            arms_data[arm] = {"steps": steps, "evals": evals, "status": status}

    drive_sync = _read_json(ROOT / "logs" / "trackb" / "drive_sync.json")

    return {
        "generated_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "smoke": smoke,
        "r0": {
            "pool_examined": r0_filtered["examined"] if r0_filtered else pool_examined,
            "pool_target": 5000,
            "pool_kept": r0_filtered["kept"] if r0_filtered else pool_kept_so_far,
            "pool_mean_recall": (r0_checks or {}).get("recall_mean", pool_mean_recall),
            "checks": r0_checks,
            "eval_temperature": (r0_temp or {}).get("temperature"),
            "evals": r0_evals,
            "gpu_hours": round((r0_clock or {}).get("seconds", 0.0) / 3600, 2),
        },
        "r1": {
            "warmstart": r1_warm,
            "sampled_episodes": r1_eps,
            "target_episodes": 2000,
        },
        "arms": arms_data,
        "drive_sync": drive_sync,
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  __AUTO_REFRESH__
  <title>Track B Live Metrics & Visual Trends</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
</head>
<body class="__BODY_CLASS__ text-[var(--foreground)] antialiased m-0">
  <div class="py-2 space-y-3">
    <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--card-border)] text-xs">
      <div class="flex items-center gap-2">
        <span class="inline-block w-2 h-2 rounded-full bg-[var(--success)]"></span>
        <span class="font-semibold">Track B Live Trends</span>
        <span id="stage-pill" class="px-2 py-0.5 rounded bg-[var(--secondary)] text-[var(--secondary-foreground)] font-mono"></span>
      </div>
      <div class="flex items-center gap-1.5">
        <button data-tab="quality" class="tab-btn px-2.5 py-1 rounded text-xs font-medium bg-[var(--primary)] text-[var(--primary-foreground)]">Recall@10 &amp; nDCG@10</button>
        <button data-tab="rl" class="tab-btn px-2.5 py-1 rounded text-xs font-medium bg-[var(--card)] text-[var(--muted-foreground)] border border-[var(--card-border)]">RL Steps &amp; Reward</button>
        <button data-tab="swarm" class="tab-btn px-2.5 py-1 rounded text-xs font-medium bg-[var(--card)] text-[var(--muted-foreground)] border border-[var(--card-border)]">Forks &amp; Messages</button>
      </div>
    </div>

    <div id="kpi-row" class="grid grid-cols-4 gap-2 text-xs"></div>

    <div class="relative w-full" style="height: 220px;">
      <canvas id="trend-canvas" class="w-full h-full"></canvas>
    </div>

    <div class="flex items-center justify-between pt-1 border-t border-[var(--card-border)] text-xs text-[var(--muted-foreground)]">
      <span id="caption-left"></span>
      <span id="caption-right" class="font-mono tabular-nums"></span>
    </div>
  </div>

  <script>
    const DATA = __SNAPSHOT_JSON__;
    let currentTab = 'quality';

    function cssVar(name, fallback) {
      const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
      return v || fallback;
    }

    function detectStage() {
      const r2a = DATA.arms && DATA.arms.r2a;
      if (r2a && r2a.steps && r2a.steps.length) {
        return `R2a RL · step ${r2a.steps[r2a.steps.length - 1].step}/200`;
      }
      if (DATA.r1 && (DATA.r1.warmstart || DATA.r1.sampled_episodes > 0)) {
        return DATA.r1.warmstart ? `R1 done (step ${DATA.r1.warmstart.step})` : `R1 sampling (${DATA.r1.sampled_episodes}/${DATA.r1.target_episodes})`;
      }
      if (DATA.r0 && (DATA.r0.pool_examined > 0 || (DATA.r0.evals && DATA.r0.evals.length))) {
        return `R0 · pool ${DATA.r0.pool_examined}/${DATA.r0.pool_target}`;
      }
      if (DATA.smoke) {
        return DATA.smoke.rl ? 'Smoke GRPO+SFT verified → R0 starting' : 'Smoke running';
      }
      return 'Initializing';
    }

    function renderKPIs() {
      const r0 = DATA.r0 || {};
      const r2a = (DATA.arms && DATA.arms.r2a) || { steps: [], evals: [] };
      const latestEval = (r2a.evals && r2a.evals.length) ? r2a.evals[r2a.evals.length - 1]
        : ((r0.evals && r0.evals.length) ? r0.evals[r0.evals.length - 1] : null);
      const smokeRecall = DATA.smoke && DATA.smoke.old_step_eval ? DATA.smoke.old_step_eval.recall : null;

      const recVal = latestEval && latestEval.recall != null ? latestEval.recall.toFixed(3)
        : (r0.pool_mean_recall != null ? r0.pool_mean_recall.toFixed(3) : (smokeRecall != null ? smokeRecall.toFixed(3) : '—'));
      const recSub = latestEval ? `ckpt100 (${latestEval.tag})` : (r0.pool_mean_recall != null ? 'R0 pool mean' : 'smoke dev (n=2)');

      const ndcgVal = latestEval && latestEval.ndcg != null ? latestEval.ndcg.toFixed(3) : 'pending ckpt100';
      const poolVal = `${r0.pool_examined || 0} / ${r0.pool_target || 5000}`;
      const keptSub = `kept (10–90%): ${r0.pool_kept || 0}`;

      const rlSteps = r2a.steps ? r2a.steps.length : (DATA.smoke && DATA.smoke.rl ? DATA.smoke.rl.after : 0);
      const slope = latestEval && latestEval.slope_per_20 != null ? (latestEval.slope_per_20 >= 0 ? '+' : '') + latestEval.slope_per_20.toFixed(4) : 'awaiting 4 evals';

      const cards = [
        { label: 'Recall@10', val: recVal, sub: recSub },
        { label: 'nDCG@10', val: ndcgVal, sub: r0.eval_temperature != null ? `eval T=${r0.eval_temperature}` : 'sweep: 0.3 / 0.7 / 1.0' },
        { label: 'R0 Pool Filter', val: poolVal, sub: keptSub },
        { label: 'RL Progress', val: `${rlSteps} steps`, sub: `slope/20: ${slope}` },
      ];
      document.getElementById('kpi-row').innerHTML = cards.map(c => `
        <div class="p-2 rounded bg-[var(--card)] border border-[var(--card-border)]">
          <div class="text-[var(--muted-foreground)]">${c.label}</div>
          <div class="text-sm font-semibold font-mono tabular-nums mt-0.5">${c.val}</div>
          <div class="text-[var(--muted-foreground)] truncate mt-0.5">${c.sub}</div>
        </div>
      `).join('');
      document.getElementById('stage-pill').textContent = detectStage();
      const syncUtc = DATA.drive_sync && DATA.drive_sync.last_save_utc ? `Drive sync: ${DATA.drive_sync.last_save_utc}` : 'Drive sync active (15s poll)';
      document.getElementById('caption-left').textContent = syncUtc;
      document.getElementById('caption-right').textContent = `Updated ${DATA.generated_utc}`;
    }

    function draw() {
      const canvas = document.getElementById('trend-canvas');
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      canvas.width = Math.max(320, rect.width) * dpr;
      canvas.height = Math.max(180, rect.height) * dpr;
      const ctx = canvas.getContext('2d');
      ctx.scale(dpr, dpr);
      const W = Math.max(320, rect.width), H = Math.max(180, rect.height);
      ctx.clearRect(0, 0, W, H);

      const isLight = document.documentElement.classList.contains('light');
      const fg = cssVar('--foreground', isLight ? '#111827' : '#f3f4f6');
      const muted = cssVar('--muted-foreground', isLight ? '#6b7280' : '#9ca3af');
      const grid = cssVar('--card-border', isLight ? '#e5e7eb' : '#374151');
      const c1 = cssVar('--chart-1', '#3b82f6');
      const c2 = cssVar('--chart-2', '#10b981');
      const c3 = cssVar('--chart-3', '#f59e0b');
      const c4 = cssVar('--chart-4', '#8b5cf6');

      const pad = { l: 42, r: 16, t: 18, b: 32 };
      const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

      const r0 = DATA.r0 || { evals: [] };
      const r2a = (DATA.arms && DATA.arms.r2a) || { steps: [], evals: [] };

      if (currentTab === 'quality') {
        // Plot ckpt100 Recall@10 & nDCG@10 across R0 baselines + R2a checkpoint evals (or smoke episodes before R0 evals finish)
        const evalRows = [...(r0.evals || []), ...(r2a.evals || [])].filter(e => e.recall != null);
        if (evalRows.length > 0) {
          drawAxes(ctx, pad, pw, ph, 0, 1.0, grid, muted, 'Score');
          const n = evalRows.length;
          const groupW = pw / Math.max(n, 1);
          const barW = Math.min(22, groupW * 0.34);
          evalRows.forEach((row, i) => {
            const cx = pad.l + (i + 0.5) * groupW;
            const rH = (row.recall || 0) * ph;
            const nH = (row.ndcg || 0) * ph;
            ctx.fillStyle = c1;
            ctx.fillRect(cx - barW - 2, pad.t + ph - rH, barW, rH);
            ctx.fillStyle = c2;
            ctx.fillRect(cx + 2, pad.t + ph - nH, barW, nH);
            ctx.fillStyle = muted;
            ctx.font = '11px monospace';
            ctx.textAlign = 'center';
            ctx.fillText((row.tag || `s${row.step}`).replace('ref-', ''), cx, pad.t + ph + 16);
          });
          drawLegend(ctx, pad.l + 6, pad.t + 4, [{ label: 'Recall@10', color: c1 }, { label: 'nDCG@10', color: c2 }], fg);
        } else {
          // Pre-eval view: Smoke episode rewards + R0 pool progress bar
          drawAxes(ctx, pad, pw, ph, 0, 1.0, grid, muted, 'Recall / Progress');
          const items = [];
          if (DATA.smoke && DATA.smoke.episodes) {
            DATA.smoke.episodes.forEach((ep, idx) => {
              items.push({ label: `smoke:${ep.variant}#${idx + 1}`, val: ep.reward || 0, color: c1 });
            });
            if (DATA.smoke.old_step_eval && DATA.smoke.old_step_eval.recall != null) {
              items.push({ label: 'smoke:ckpt(n=2)', val: DATA.smoke.old_step_eval.recall, color: c2 });
            }
          }
          items.push({ label: `R0 pool (${r0.pool_examined || 0}/5k)`, val: (r0.pool_examined || 0) / 5000, color: c3 });
          if (r0.pool_mean_recall != null) {
            items.push({ label: 'R0 pool Recall@10', val: r0.pool_mean_recall, color: c2 });
          }
          const groupW = pw / Math.max(items.length, 1);
          const barW = Math.min(36, groupW * 0.45);
          items.forEach((it, i) => {
            const cx = pad.l + (i + 0.5) * groupW;
            const bH = Math.max(2, it.val * ph);
            ctx.fillStyle = it.color;
            ctx.fillRect(cx - barW / 2, pad.t + ph - bH, barW, bH);
            ctx.fillStyle = fg;
            ctx.font = '11px monospace';
            ctx.textAlign = 'center';
            ctx.fillText(it.val.toFixed(2), cx, pad.t + ph - bH - 5);
            ctx.fillStyle = muted;
            ctx.fillText(it.label, cx, pad.t + ph + 16);
          });
        }
      } else if (currentTab === 'rl') {
        const steps = r2a.steps || [];
        drawAxes(ctx, pad, pw, ph, 0, 1.0, grid, muted, 'Reward / Recall');
        if (steps.length > 0) {
          plotLine(ctx, steps.map(s => s.step), steps.map(s => s.recall || 0), pad, pw, ph, 0, 1.0, c1);
          plotLine(ctx, steps.map(s => s.step), steps.map(s => s.reward || 0), pad, pw, ph, 0, 1.0, c2);
          if (r2a.evals && r2a.evals.length) {
            plotLine(ctx, r2a.evals.map(e => e.step), r2a.evals.map(e => e.recall || 0), pad, pw, ph, 0, 1.0, c3, true);
          }
          drawLegend(ctx, pad.l + 6, pad.t + 4, [
            { label: 'Train Recall@10', color: c1 },
            { label: 'Team Reward', color: c2 },
            { label: 'ckpt100 Eval Recall@10', color: c3 },
          ], fg);
        } else {
          drawEmptyNote(ctx, W, H, muted, DATA.smoke && DATA.smoke.rl
            ? `Smoke GRPO step 0→1 verified (loss=${DATA.smoke.rl.metrics['loss/train'].toFixed(4)}, grad_norm=${DATA.smoke.rl.metrics['loss/grad_norm'].toFixed(2)}). R2a steps stream here after R0 & R1.`
            : 'Waiting for first RL step...');
        }
      } else {
        const steps = r2a.steps || [];
        const maxY = Math.max(4, ...steps.map(s => Math.max(s.forks_mean || 0, s.messages_mean || 0, s.agents_mean || 0)));
        drawAxes(ctx, pad, pw, ph, 0, maxY, grid, muted, 'Count / team');
        if (steps.length > 0) {
          plotLine(ctx, steps.map(s => s.step), steps.map(s => s.agents_mean || 0), pad, pw, ph, 0, maxY, c4);
          plotLine(ctx, steps.map(s => s.step), steps.map(s => s.forks_mean || 0), pad, pw, ph, 0, maxY, c1);
          plotLine(ctx, steps.map(s => s.step), steps.map(s => s.messages_mean || 0), pad, pw, ph, 0, maxY, c2);
          drawLegend(ctx, pad.l + 6, pad.t + 4, [
            { label: 'Agents/team', color: c4 },
            { label: 'Forks/team', color: c1 },
            { label: 'Messages/team', color: c2 },
          ], fg);
        } else {
          const r0c = r0.checks;
          drawEmptyNote(ctx, W, H, muted, r0c
            ? `R0 base swarm: forks/ep=${r0c.forks_mean}, msgs/ep=${r0c.messages_mean}, malformed=${r0c.malformed_rate}. R2a step curves appear during RL.`
            : 'Forks/team and Messages/team curves populate automatically during R0 & R2a (watches against swarm collapse).');
        }
      }
    }

    function drawAxes(ctx, pad, pw, ph, yMin, yMax, grid, muted, yLabel) {
      ctx.strokeStyle = grid;
      ctx.lineWidth = 1;
      ctx.font = '11px monospace';
      ctx.fillStyle = muted;
      ctx.textAlign = 'right';
      for (let i = 0; i <= 4; i++) {
        const frac = i / 4;
        const y = pad.t + ph - frac * ph;
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(pad.l + pw, y);
        ctx.stroke();
        const val = yMin + frac * (yMax - yMin);
        ctx.fillText(val.toFixed(2), pad.l - 6, y + 3);
      }
    }

    function plotLine(ctx, xs, ys, pad, pw, ph, yMin, yMax, color, dots = false) {
      if (!xs.length) return;
      const xMin = Math.min(...xs), xMax = Math.max(...xs, xMin + 1);
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      xs.forEach((x, idx) => {
        const px = pad.l + ((x - xMin) / (xMax - xMin)) * pw;
        const py = pad.t + ph - ((ys[idx] - yMin) / (yMax - yMin)) * ph;
        if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
      if (dots || xs.length <= 25) {
        xs.forEach((x, idx) => {
          const px = pad.l + ((x - xMin) / (xMax - xMin)) * pw;
          const py = pad.t + ph - ((ys[idx] - yMin) / (yMax - yMin)) * ph;
          ctx.beginPath();
          ctx.arc(px, py, 3, 0, Math.PI * 2);
          ctx.fill();
        });
      }
    }

    function drawLegend(ctx, x, y, items, fg) {
      let cx = x;
      ctx.font = '11px sans-serif';
      ctx.textAlign = 'left';
      items.forEach(it => {
        ctx.fillStyle = it.color;
        ctx.fillRect(cx, y - 7, 10, 10);
        ctx.fillStyle = fg;
        ctx.fillText(it.label, cx + 14, y + 2);
        cx += ctx.measureText(it.label).width + 28;
      });
    }

    function drawEmptyNote(ctx, W, H, muted, text) {
      ctx.fillStyle = muted;
      ctx.font = '12px sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(text, W / 2, H / 2);
    }

    document.querySelectorAll('.tab-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        currentTab = btn.dataset.tab;
        document.querySelectorAll('.tab-btn').forEach(b => {
          const active = b === btn;
          b.className = active
            ? 'tab-btn px-2.5 py-1 rounded text-xs font-medium bg-[var(--primary)] text-[var(--primary-foreground)]'
            : 'tab-btn px-2.5 py-1 rounded text-xs font-medium bg-[var(--card)] text-[var(--muted-foreground)] border border-[var(--card-border)]';
        });
        draw();
      });
    });

    window.addEventListener('resize', draw);
    window.addEventListener('themechange', draw);
    renderKPIs();
    draw();
  </script>
</body>
</html>
"""


def render_html(snapshot: dict[str, Any], *, auto_refresh_s: int | None = None, standalone: bool = False) -> str:
    refresh = f'<meta http-equiv="refresh" content="{auto_refresh_s}" />' if auto_refresh_s else ""
    body_cls = "bg-[var(--background)] p-4 max-w-4xl mx-auto" if standalone else "bg-transparent p-0"
    return (
        HTML_TEMPLATE.replace("__AUTO_REFRESH__", refresh)
        .replace("__BODY_CLASS__", body_cls)
        .replace("__SNAPSHOT_JSON__", json.dumps(snapshot))
    )


def main() -> None:
    import sys

    snap = collect_snapshot()
    RUNS.mkdir(parents=True, exist_ok=True)
    # 1. Auto-refreshing standalone browser file updated every 10m by autopull
    (RUNS / "dashboard.html").write_text(render_html(snap, auto_refresh_s=30, standalone=True), encoding="utf-8")
    # 2. Optional inline widget output path (e.g. artifact dir)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(render_html(snap, auto_refresh_s=None, standalone=False), encoding="utf-8")


if __name__ == "__main__":
    main()
