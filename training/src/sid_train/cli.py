"""sid-train: Track B stages on the GPU host (ops/trackb/gpu/run.sh starts them under nohup).

  sid-train smoke [--clean]                 whole chain once with a throwaway model
  sid-train r0                              base model: pool filter, checks, eval-temperature sweep
  sid-train warmstart --arm r1|r2c-warm     sample, keep the best, fine-tune; records warmstart.json
  sid-train rl --arm r2a|r2b|r2c|r2s        GRPO loop with checkpoint evaluation every 20 steps
  sid-train eval --arm A --step N           one more checkpoint evaluation (any slice, samples)
  sid-train manifest --arm A                GPU host: checkpoint digests
  sid-train pull-plan --arm A               local host: steps to copy (needs runs/track-b/<A>/manifest.json)
  sid-train verify --arm A                  local host: digest the copies -> runs/track-b/<A>/verified.json
  sid-train prune --arm A [--apply]         GPU host: delete checkpoints verified locally (never warm starts)
  sid-train status                          every arm's status.json, warm start and R0 summary
  sid-train check                           ART, CUDA, datasets and slices, wiki18 identity
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from typing import Any

from .settings import TRACK_B, TrackB, arm_dir


def _status(cfg: TrackB) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ["smoke", *cfg["arms"]]:
        d = arm_dir(name)
        entry = {f.stem: json.loads(f.read_text()) for f in (d / n for n in ("status.json", "warmstart.json", "checks.json",
                 "eval_temperature.json", "smoke.json")) if f.exists()}  # fmt: skip
        if (d / "filtered_pool.json").exists():
            pool = json.loads((d / "filtered_pool.json").read_text())
            entry["filtered_pool"] = {"examined": pool["examined"], "kept": pool["kept"]}
        entry.get("warmstart", {}).pop("kept_ids", None)
        if entry:
            out[name] = entry
    return out


def _check(cfg: TrackB) -> dict[str, Any]:
    """Before any GPU stage: ART and CUDA present, and the box's wiki18 is the index the datasets'
    gold passages were computed on (data/wiki18/identity.json vs each dataset.json)."""
    import importlib.metadata

    from sid_eval.datasets import EVAL_DATA, WIKI18_DIR
    from sid_eval.slices import slice_path

    out: dict[str, Any] = {}
    ident_path = WIKI18_DIR / "identity.json"
    ident = json.loads(ident_path.read_text()) if ident_path.exists() else None
    out["wiki18"] = ident
    keys = ("index_fingerprint", "registry_sha256", "titles_sha256")
    for name in (cfg["train_dataset"], cfg["dev_dataset"]):
        prov_path = EVAL_DATA / name / "dataset.json"
        prov = json.loads(prov_path.read_text()) if prov_path.exists() else None
        corpus = (prov or {}).get("corpus") or {}
        out[name] = {
            "prepared": prov is not None,
            "n_queries": (prov or {}).get("n_queries"),
            "slices": slice_path(name).exists(),
            "index_matches": bool(ident and prov and all(corpus.get(k) == ident.get(k) for k in keys)),
        }
    try:
        out["art"] = importlib.metadata.version("openpipe-art")
    except importlib.metadata.PackageNotFoundError:
        out["art"] = None
    try:
        import torch

        out["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        out["cuda"] = None
    out["ok"] = bool(
        out["art"] == cfg["art_version"] and out["cuda"]
        and all(out[n]["prepared"] and out[n]["slices"] and out[n]["index_matches"] for n in (cfg["train_dataset"], cfg["dev_dataset"]))
    )  # fmt: skip
    return out


async def _eval(cfg: TrackB, args: argparse.Namespace) -> None:
    from .evaluate import run_eval
    from .runtime import Clock, eval_temperature, live_policy, questions, source_of
    from .settings import append_jsonl

    arm = cfg.arm(args.arm)
    assert arm.model
    qs = questions(cfg["dev_dataset"], args.slice)
    temperature = eval_temperature(cfg) if args.temperature is None else args.temperature
    clock = Clock(args.arm)
    variant = args.variant or arm.variant
    max_agents = args.max_agents or arm.max_agents
    v_part = f"-{variant}" if args.variant else ""
    a_part = f"-a{max_agents}" if args.max_agents and args.max_agents != arm.max_agents else ""
    async with live_policy(cfg, args.arm, arm.model) as live:
        for sample in range(args.samples):
            tag = f"extra-{args.slice}{v_part}{a_part}-s{args.step:04d}-t{temperature:g}-r{sample}"
            row = await run_eval(live, cfg, args.arm, variant, max_agents, qs, temperature, args.step,
                                 tag, source_of(cfg["dev_dataset"]))  # fmt: skip
            append_jsonl(arm_dir(args.arm) / "evals.jsonl", row | {"slice": args.slice, "gpu_hours": clock.hours})
            print(json.dumps(row))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="sid-train", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    sm = sub.add_parser("smoke")
    sm.add_argument("--clean", action="store_true", help="delete tb-smoke's checkpoints afterwards")
    sub.add_parser("r0")
    ws = sub.add_parser("warmstart")
    ws.add_argument("--arm", required=True)
    rl = sub.add_parser("rl")
    rl.add_argument("--arm", required=True)
    rl.add_argument("--auto-stop", action="store_true", help="stop when the checkpoint-evaluation slope falls under rl.stop_slope")
    rl.add_argument("--max-steps", type=int, help="stop at this step (default rl.max_steps); used to match GPU hours")
    rl.add_argument("--no-warm-start", action="store_true", help="allow starting from the base model")
    ev = sub.add_parser("eval")
    ev.add_argument("--arm", required=True)
    ev.add_argument("--step", type=int, required=True)
    ev.add_argument("--slice", default="ckpt100", help="opendev slice: ckpt100 or dev500")
    ev.add_argument("--samples", type=int, default=1)
    ev.add_argument("--temperature", type=float)
    ev.add_argument("--variant", help="evaluate under another variant (e.g. TB-nomsg with R2a's policy)")
    ev.add_argument("--max-agents", type=int, help="override max_agents for extra variant evaluations")
    mf = sub.add_parser("manifest")
    mf.add_argument("--arm", required=True)
    pp = sub.add_parser("pull-plan")
    pp.add_argument("--arm", required=True)
    vf = sub.add_parser("verify")
    vf.add_argument("--arm", required=True)
    pr = sub.add_parser("prune")
    pr.add_argument("--arm", required=True)
    pr.add_argument("--drop-unevaluated", action="store_true", help="also delete never-evaluated steps that were not pulled")
    pr.add_argument("--apply", action="store_true", help="delete (default: print what would be deleted)")
    sub.add_parser("status")
    sub.add_parser("check")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = TrackB.load()
    TRACK_B.mkdir(parents=True, exist_ok=True)

    if args.cmd == "smoke":
        from .smoke import run_smoke

        out = asyncio.run(run_smoke(cfg, clean=args.clean))
        print(json.dumps(out["checks"], indent=2))
        sys.exit(0 if out["ok"] else 1)
    if args.cmd == "r0":
        from .evaluate import run_r0

        asyncio.run(run_r0(cfg))
    elif args.cmd == "warmstart":
        from .warmstart import run_warmstart

        body = asyncio.run(run_warmstart(cfg, args.arm))
        print(json.dumps({k: v for k, v in body.items() if k != "kept_ids"}, indent=2))
    elif args.cmd == "rl":
        from .train import run_rl

        asyncio.run(run_rl(cfg, args.arm, auto_stop=args.auto_stop, max_steps=args.max_steps, require_warm_start=not args.no_warm_start))
    elif args.cmd == "eval":
        asyncio.run(_eval(cfg, args))
    elif args.cmd == "manifest":
        from .prune import manifest

        print(json.dumps(manifest(cfg, args.arm), indent=2))
    elif args.cmd == "pull-plan":
        from .prune import pull_plan

        print(" ".join(str(s) for s in pull_plan(cfg, args.arm)))
    elif args.cmd == "verify":
        from .prune import verify

        body = verify(cfg, args.arm)
        print(json.dumps({k: body[k] for k in ("arm", "model", "mismatched")} | {"verified": len(body["steps"])}))
        sys.exit(1 if body["mismatched"] else 0)
    elif args.cmd == "prune":
        from .prune import prune

        print(json.dumps(prune(cfg, args.arm, args.drop_unevaluated, args.apply), indent=2))
    elif args.cmd == "status":
        print(json.dumps(_status(cfg), indent=2))
    elif args.cmd == "check":
        out = _check(cfg)
        print(json.dumps(out, indent=2))
        sys.exit(0 if out["ok"] else 1)


if __name__ == "__main__":
    main()
