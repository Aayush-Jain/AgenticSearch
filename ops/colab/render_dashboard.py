#!/usr/bin/env python3
"""Builds a self-contained Track B live visual trend HTML dashboard from local runs/track-b/ files.

100% read-only against local pulled files (never touches or interrupts the remote GPU VM).
Supports R0, R1, R2a (decentralised swarm), and R2c-warm / R2c (central coordinator + follow-up).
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


def _warm_block(arm_name: str) -> dict[str, Any]:
    warm = _read_json(RUNS / arm_name / "warmstart.json")
    if warm and "kept_ids" in warm:
        warm = {k: v for k, v in warm.items() if k != "kept_ids"}
    eps = len(_read_jsonl(RUNS / arm_name / "episodes.jsonl"))
    return {"warmstart": warm, "sampled_episodes": eps, "target_episodes": 2000}


def collect_snapshot() -> dict[str, Any]:
    smoke = _read_json(RUNS / "smoke" / "smoke.json")
    r0_dir = RUNS / "r0"
    r0_pool = _read_jsonl(r0_dir / "pool.jsonl")
    r0_filtered = _read_json(r0_dir / "filtered_pool.json")
    r0_checks = _read_json(r0_dir / "checks.json")
    r0_temp = _read_json(r0_dir / "eval_temperature.json")
    r0_evals = _read_jsonl(r0_dir / "evals.jsonl")
    r0_clock = _read_json(r0_dir / "clock.json")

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

    arms_data: dict[str, Any] = {}
    step_keys = (
        "step",
        "reward",
        "recall",
        "ndcg",
        "agents_mean",
        "forks_mean",
        "messages_mean",
        "tokens_mean",
        "malformed_rate",
        "step_s",
        "gpu_hours",
    )
    for arm in ("r2a", "r2b", "r2c", "r2s"):
        d = RUNS / arm
        steps = [{k: s[k] for k in step_keys if k in s} for s in _read_jsonl(d / "steps.jsonl")]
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
        "r1": _warm_block("r1"),
        "r2c_warm": _warm_block("r2c-warm"),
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
        <div class="flex items-center gap-1 ml-1">
          <button data-arm="r2s" class="arm-btn px-2 py-0.5 rounded text-xs font-mono border border-[var(--card-border)]">R2s (Single)</button>
          <button data-arm="r2b" class="arm-btn px-2 py-0.5 rounded text-xs font-mono border border-[var(--card-border)]">R2b (No-Msg)</button>
          <button data-arm="r2c" class="arm-btn px-2 py-0.5 rounded text-xs font-mono border border-[var(--card-border)]">R2c (Coord)</button>
          <button data-arm="r2a" class="arm-btn px-2 py-0.5 rounded text-xs font-mono border border-[var(--card-border)]">R2a (Swarm)</button>
        </div>
      </div>
      <div class="flex items-center gap-1.5">
        <button data-tab="quality" class="tab-btn px-2.5 py-1 rounded text-xs font-medium bg-[var(--primary)] text-[var(--primary-foreground)]">Recall@10 &amp; nDCG@10</button>
        <button data-tab="rl" class="tab-btn px-2.5 py-1 rounded text-xs font-medium bg-[var(--card)] text-[var(--muted-foreground)] border border-[var(--card-border)]">RL Steps &amp; Reward</button>
        <button data-tab="swarm" class="tab-btn px-2.5 py-1 rounded text-xs font-medium bg-[var(--card)] text-[var(--muted-foreground)] border border-[var(--card-border)]">Agents &amp; Coord</button>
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
    const hasR2s = Boolean(DATA.arms && DATA.arms.r2s);
    const hasR2b = Boolean(DATA.arms && DATA.arms.r2b);
    const hasR2c = Boolean((DATA.arms && DATA.arms.r2c) || (DATA.r2c_warm && (DATA.r2c_warm.warmstart || DATA.r2c_warm.sampled_episodes > 0)));
    let currentArm = hasR2s ? 'r2s' : (hasR2b ? 'r2b' : (hasR2c ? 'r2c' : 'r2a'));
    let currentTab = 'quality';

    function cssVar(name, fallback) {
      const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
      return v || fallback;
    }

    function detectStage() {
      const r2s = DATA.arms && DATA.arms.r2s;
      if (r2s && r2s.steps && r2s.steps.length) {
        const st = r2s.steps[r2s.steps.length - 1].step;
        return r2s.status && r2s.status.finished ? `R2s done · step ${st}/100` : `R2s RL · step ${st}/100`;
      }
      if (r2s && r2s.evals && r2s.evals.length) {
        return `R2s RL · step 0 eval done → step 1`;
      }
      const r2b = DATA.arms && DATA.arms.r2b;
      if (r2b && r2b.steps && r2b.steps.length) {
        const st = r2b.steps[r2b.steps.length - 1].step;
        return r2b.status && r2b.status.finished ? `R2b done · step ${st}/100` : `R2b RL · step ${st}/100`;
      }
      if (r2b && r2b.evals && r2b.evals.length) {
        return `R2b RL · step 1 eval done → step 2`;
      }
      const r2c = DATA.arms && DATA.arms.r2c;
      const r2cw = DATA.r2c_warm;
      if (r2c && r2c.steps && r2c.steps.length) {
        const st = r2c.steps[r2c.steps.length - 1].step;
        return r2c.status && r2c.status.finished ? `R2c done · step ${st}/100` : `R2c RL · step ${st}/100`;
      }
      if (r2c && r2c.evals && r2c.evals.length) {
        return `R2c RL · step 1 eval done → step 2`;
      }
      if (r2cw && (r2cw.warmstart || r2cw.sampled_episodes > 0)) {
        return r2cw.warmstart
          ? `R2c-warm done (step ${r2cw.warmstart.step}) → R2c starting`
          : `R2c-warm sampling (${r2cw.sampled_episodes}/${r2cw.target_episodes})`;
      }
      const r2a = DATA.arms && DATA.arms.r2a;
      if (r2a && r2a.steps && r2a.steps.length) {
        const st = r2a.steps[r2a.steps.length - 1].step;
        return r2a.status && r2a.status.finished ? `R2a done · step ${st}/100 (R2c launching)` : `R2a RL · step ${st}/100`;
      }
      return 'Initializing';
    }

    function fmtDelta(d) {
      if (d == null || isNaN(d)) return '';
      const sign = d >= 0 ? '+' : '';
      return `${sign}${d.toFixed(3)}`;
    }

    function deltaSpan(d, suffix = '') {
      if (d == null || isNaN(d)) return '';
      const cls = d > 0.0005 ? 'text-[var(--success)]' : (d < -0.0005 ? 'text-[var(--error)]' : 'text-[var(--muted-foreground)]');
      return `<span class="${cls} font-mono">${fmtDelta(d)}${suffix}</span>`;
    }

    function getR0Base(arm) {
      const evs = (DATA.r0 && DATA.r0.evals) || [];
      const t = (DATA.r0 && DATA.r0.eval_temperature) || 0.7;
      if (arm === 'r2c') {
        return evs.find(e => e.variant === 'TB-coord') || null;
      }
      if (arm === 'r2s') {
        return evs.find(e => e.variant === 'TB-single') || null;
      }
      return evs.find(e => e.variant === 'TB-swarm' && Math.abs((e.temperature || 0) - t) < 0.01) || evs[0] || null;
    }

    function syncArmButtons() {
      document.querySelectorAll('.arm-btn').forEach(b => {
        const active = b.dataset.arm === currentArm;
        b.className = active
          ? 'arm-btn px-2 py-0.5 rounded text-xs font-mono bg-[var(--primary)] text-[var(--primary-foreground)]'
          : 'arm-btn px-2 py-0.5 rounded text-xs font-mono bg-[var(--card)] text-[var(--muted-foreground)] border border-[var(--card-border)]';
      });
    }

    function renderKPIs() {
      const base = getR0Base(currentArm);
      const warm = currentArm === 'r2c' ? (DATA.r2c_warm || {}) : (DATA.r1 || {});
      const armObj = (DATA.arms && DATA.arms[currentArm]) || { steps: [], evals: [] };
      const armEvals = (armObj.evals || []).filter(e => e.recall != null);
      const armSteps = armObj.steps || [];
      const latestStep = armSteps.length ? armSteps[armSteps.length - 1] : null;
      const prevStep = armSteps.length >= 2 ? armSteps[armSteps.length - 2] : null;

      const latestEval = armEvals.length ? armEvals[armEvals.length - 1] : base;
      const prevEval = armEvals.length >= 2 ? armEvals[armEvals.length - 2] : (armEvals.length === 1 ? base : null);

      const recVal = latestEval && latestEval.recall != null ? latestEval.recall.toFixed(3) : '—';
      const recDeltaPrev = (latestEval && prevEval && latestEval !== prevEval) ? (latestEval.recall - prevEval.recall) : null;
      const recDeltaBase = (latestEval && base && latestEval !== base) ? (latestEval.recall - base.recall) : null;
      const recSub = armEvals.length
        ? `${latestEval.tag}: ${deltaSpan(recDeltaPrev, ' prev')} · ${deltaSpan(recDeltaBase, ' vs R0')}`
        : (warm.sampled_episodes > 0 && !warm.warmstart
            ? `R0 ${currentArm === 'r2c' ? 'TB-coord' : 'TB-swarm'} (${warm.sampled_episodes}/2000 warm eps)`
            : `R0 ${currentArm === 'r2c' ? 'TB-coord 0.423' : 'TB-swarm 0.294'} (R2a peak 0.562)`);

      const ndcgVal = latestEval && latestEval.ndcg != null ? latestEval.ndcg.toFixed(3) : '—';
      const ndcgDeltaPrev = (latestEval && prevEval && latestEval !== prevEval) ? (latestEval.ndcg - prevEval.ndcg) : null;
      const ndcgDeltaBase = (latestEval && base && latestEval !== base) ? (latestEval.ndcg - base.ndcg) : null;
      const ndcgSub = armEvals.length
        ? `${latestEval.tag}: ${deltaSpan(ndcgDeltaPrev, ' prev')} · ${deltaSpan(ndcgDeltaBase, ' vs R0')}`
        : `R0 ${currentArm === 'r2c' ? 'TB-coord 0.363' : 'TB-swarm 0.302'} (R2a peak 0.480)`;

      const stepVal = latestStep
        ? `Step ${latestStep.step} · R ${latestStep.recall.toFixed(2)} / N ${latestStep.ndcg.toFixed(2)}`
        : (warm.warmstart
            ? `${currentArm}-warm@${warm.warmstart.step} ready`
            : `Warm ${warm.sampled_episodes || 0}/${warm.target_episodes || 2000}`);
      const stepSub = latestStep
        ? (prevStep
            ? `Δstep: R ${deltaSpan(latestStep.recall - prevStep.recall)} · N ${deltaSpan(latestStep.ndcg - prevStep.ndcg)}`
            : `first RL step (rew ${latestStep.reward.toFixed(3)})`)
        : (warm.warmstart
            ? `kept ${warm.warmstart.kept} eps (rew ${warm.warmstart.reward_kept})`
            : `sampling TB-coord on filtered pool`);

      const slope = latestEval && latestEval.slope_per_20 != null ? fmtDelta(latestEval.slope_per_20) : 'awaiting 4 evals';
      const coordVal = latestStep
        ? (currentArm === 'r2c'
            ? `${(latestStep.agents_mean || 0).toFixed(2)} agents/ep`
            : `${(latestStep.forks_mean || 0).toFixed(2)}f / ${(latestStep.messages_mean || 0).toFixed(2)}m`)
        : (currentArm === 'r2c' ? 'R0: 2.64 agents/ep' : 'R0: 0.24f / 0.08m');
      const coordSub = `slope/20: ${slope}`;

      const cards = [
        { label: `${currentArm.toUpperCase()} ckpt100 Recall@10`, val: recVal, subHtml: recSub },
        { label: `${currentArm.toUpperCase()} ckpt100 nDCG@10`, val: ndcgVal, subHtml: ndcgSub },
        { label: 'Per-Step Recall / nDCG', val: stepVal, subHtml: stepSub },
        { label: currentArm === 'r2c' ? 'Searchers & Slope' : 'Swarm Forks & Slope', val: coordVal, subHtml: coordSub },
      ];
      document.getElementById('kpi-row').innerHTML = cards.map(c => `
        <div class="p-2 rounded bg-[var(--card)] border border-[var(--card-border)]">
          <div class="text-[var(--muted-foreground)]">${c.label}</div>
          <div class="text-sm font-semibold font-mono tabular-nums mt-0.5">${c.val}</div>
          <div class="text-[var(--muted-foreground)] truncate mt-0.5">${c.subHtml}</div>
        </div>
      `).join('');
      document.getElementById('stage-pill').textContent = detectStage();
      const syncUtc = DATA.drive_sync && DATA.drive_sync.last_save_utc ? `Drive sync: ${DATA.drive_sync.last_save_utc}` : 'Drive sync active (15s poll)';
      document.getElementById('caption-left').textContent = syncUtc;
      document.getElementById('caption-right').textContent = `Updated ${DATA.generated_utc}`;
      syncArmButtons();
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

      const base = getR0Base(currentArm);
      const armObj = (DATA.arms && DATA.arms[currentArm]) || { steps: [], evals: [] };
      const r2aPeak = 0.5617;

      if (currentTab === 'quality') {
        const r0Rows = ((DATA.r0 && DATA.r0.evals) || []).filter(e =>
          e.tag === 'ref-TB-coord' || e.tag === 'sweep-t0.7' || e.tag === 'ref-TB-width' || e.tag === 'ref-TB-single'
        );
        const armRows = (armObj.evals || []).filter(e => e.recall != null).map(e => ({ ...e, _isArm: true }));
        const evalRows = [...r0Rows, ...armRows];
        drawAxes(ctx, pad, pw, ph, 0, 1.0, grid, muted);

        // Reference dashed line for R2a peak (0.562)
        const peakY = pad.t + ph - r2aPeak * ph;
        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = c3;
        ctx.beginPath();
        ctx.moveTo(pad.l, peakY);
        ctx.lineTo(pad.l + pw, peakY);
        ctx.stroke();
        ctx.fillStyle = c3;
        ctx.font = '10px monospace';
        ctx.textAlign = 'right';
        ctx.fillText('R2a peak 0.562 (s80)', pad.l + pw - 4, peakY - 4);
        ctx.restore();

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
          if (row._isArm && base) {
            const dR = (row.recall || 0) - (base.recall || 0);
            ctx.fillStyle = dR >= 0 ? cssVar('--success', '#10b981') : cssVar('--error', '#ef4444');
            ctx.font = '10px monospace';
            ctx.textAlign = 'center';
            ctx.fillText((dR >= 0 ? '+' : '') + dR.toFixed(2), cx, pad.t + ph - Math.max(rH, nH) - 4);
          }
          ctx.fillStyle = muted;
          ctx.font = '10px monospace';
          ctx.textAlign = 'center';
          const lbl = (row.tag || `s${row.step}`).replace('ref-TB-', 'R0:').replace('sweep-t0.7', 'R0:swarm').replace('step00', 's').replace('step0', 's');
          ctx.fillText(lbl, cx, pad.t + ph + 16);
        });
        drawLegend(ctx, pad.l + 6, pad.t + 4, [
          { label: `${currentArm.toUpperCase()} Recall@10 (Δ vs R0)`, color: c1 },
          { label: 'nDCG@10', color: c2 },
        ], fg);
      } else if (currentTab === 'rl') {
        const steps = armObj.steps || [];
        const evals = (armObj.evals || []).filter(e => e.recall != null);
        const otherEvals = (((DATA.arms && DATA.arms[currentArm === 'r2c' ? 'r2a' : 'r2c']) || {}).evals || []).filter(e => e.recall != null);
        drawAxes(ctx, pad, pw, ph, 0, 1.0, grid, muted);
        if (steps.length > 0 || evals.length > 0) {
          if (steps.length > 0) {
            plotLine(ctx, steps.map(s => s.step), steps.map(s => s.recall || 0), pad, pw, ph, 1, 100, 0, 1.0, c1);
            plotLine(ctx, steps.map(s => s.step), steps.map(s => s.ndcg || 0), pad, pw, ph, 1, 100, 0, 1.0, c2);
          }
          if (otherEvals.length > 0) {
            plotLine(ctx, otherEvals.map(e => e.step), otherEvals.map(e => e.recall || 0), pad, pw, ph, 1, 100, 0, 1.0, muted, true);
          }
          if (evals.length > 0) {
            plotLine(ctx, evals.map(e => e.step), evals.map(e => e.recall || 0), pad, pw, ph, 1, 100, 0, 1.0, c3, true);
            plotLine(ctx, evals.map(e => e.step), evals.map(e => e.ndcg || 0), pad, pw, ph, 1, 100, 0, 1.0, c4, true);
          }
          drawLegend(ctx, pad.l + 6, pad.t + 4, [
            { label: 'Step R@10', color: c1 },
            { label: 'ckpt100 R@10', color: c3 },
            { label: 'ckpt100 nDCG@10', color: c4 },
            { label: `${currentArm === 'r2c' ? 'R2a' : 'R2c'} ckpt100 R@10`, color: muted },
          ], fg);
        } else {
          const w = DATA.r2c_warm || {};
          drawEmptyNote(ctx, W, H, muted, `R2c-warm sampling (${w.sampled_episodes || 0}/${w.target_episodes || 2000} episodes) → R2c steps 1..100 & ckpt100 evals (1,20,40,60,80,100) stream here.`);
        }
      } else {
        const steps = armObj.steps || [];
        const maxY = Math.max(4.2, ...steps.map(s => Math.max(s.forks_mean || 0, s.messages_mean || 0, s.agents_mean || 0)));
        drawAxes(ctx, pad, pw, ph, 0, maxY, grid, muted);
        if (steps.length > 0) {
          plotLine(ctx, steps.map(s => s.step), steps.map(s => s.agents_mean || 0), pad, pw, ph, 1, 100, 0, maxY, c4);
          if (currentArm !== 'r2c') {
            plotLine(ctx, steps.map(s => s.step), steps.map(s => s.forks_mean || 0), pad, pw, ph, 1, 100, 0, maxY, c1);
            plotLine(ctx, steps.map(s => s.step), steps.map(s => s.messages_mean || 0), pad, pw, ph, 1, 100, 0, maxY, c2);
          }
          drawLegend(ctx, pad.l + 6, pad.t + 4, currentArm === 'r2c'
            ? [{ label: 'Searchers / query (up to 3 planned + 1 follow-up)', color: c4 }]
            : [
                { label: 'Agents/team', color: c4 },
                { label: 'Forks/team', color: c1 },
                { label: 'Messages/team', color: c2 },
              ], fg);
        } else {
          drawEmptyNote(ctx, W, H, muted, 'R2c searcher + follow-up counts per step populate automatically once R2c RL starts.');
        }
      }
    }

    function drawAxes(ctx, pad, pw, ph, yMin, yMax, grid, muted) {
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

    function plotLine(ctx, xs, ys, pad, pw, ph, xMinFixed, xMaxFixed, yMin, yMax, color, dots = false) {
      if (!xs.length) return;
      const xMin = xMinFixed != null ? xMinFixed : Math.min(...xs);
      const xMax = xMaxFixed != null ? Math.max(xMaxFixed, ...xs) : Math.max(...xs, xMin + 1);
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      xs.forEach((x, idx) => {
        const px = pad.l + ((x - xMin) / Math.max(1, xMax - xMin)) * pw;
        const py = pad.t + ph - ((ys[idx] - yMin) / (yMax - yMin)) * ph;
        if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
      if (dots || xs.length <= 25) {
        xs.forEach((x, idx) => {
          const px = pad.l + ((x - xMin) / Math.max(1, xMax - xMin)) * pw;
          const py = pad.t + ph - ((ys[idx] - yMin) / (yMax - yMin)) * ph;
          ctx.beginPath();
          ctx.arc(px, py, 3.2, 0, Math.PI * 2);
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
        cx += ctx.measureText(it.label).width + 24;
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

    document.querySelectorAll('.arm-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        currentArm = btn.dataset.arm;
        renderKPIs();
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
    (RUNS / "dashboard.html").write_text(render_html(snap, auto_refresh_s=30, standalone=True), encoding="utf-8")
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(render_html(snap, auto_refresh_s=None, standalone=False), encoding="utf-8")


if __name__ == "__main__":
    main()
