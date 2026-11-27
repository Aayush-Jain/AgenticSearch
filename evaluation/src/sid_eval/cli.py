"""sid-eval: prepare datasets and slices, run ladder variants, score and report.

    sid-eval prepare [scifact|bcp ...]
    sid-eval run --experiment E --dataset bcp --slice dev --variants A,B,C,D1,C-matched,D2
    sid-eval run --experiment E --dataset bcp --slice dev --variants E-C --set collab.delivery=next_turn
    sid-eval report --experiment E
    sid-eval progress --experiment E
    sid-eval compare bcp-dev:B bcp-dev-v3:D1 bcp-dev-v3:D2
    sid-eval export-trajectories bcp-dev:F [--for-training]
    sid-eval telemetry [--since 2026-11-21]
    sid-eval research record --experiment E | --all | --match 'track-b-*'
    sid-eval research index | paper | schema
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
from pathlib import Path

from sid_orchestrator.variants import parse_set

from .datasets import load_dataset, prepare_bcp, prepare_opendev, prepare_opentrain, prepare_scifact
from .report import build_report
from .runner import ALL_VARIANTS, KIND_ORDER, ExperimentSpec, Services, run_variant, variant_def
from .slices import freeze_slices, load_slice, slice_path

# opendev / opentrain: Track B open multi-hop QA over wiki18-v1 (docs/track-b/README.md).
DATASETS = ["scifact", "bcp", "opendev", "opentrain"]
PREPARE = {"scifact": prepare_scifact, "bcp": prepare_bcp, "opendev": prepare_opendev, "opentrain": prepare_opentrain}


def _prepare(names: list[str]) -> None:
    for name in names or ["scifact", "bcp"]:
        out = PREPARE[name]()
        print(f"{name}: prepared {out}")
        if not slice_path(name).exists():
            print(f"{name}: froze slices at {freeze_slices(load_dataset(name))}")


async def _run(args: argparse.Namespace) -> None:
    ds = load_dataset(args.dataset)
    spec = ExperimentSpec(
        experiment_id=args.experiment,
        dataset=args.dataset,
        slice=args.slice,
        max_agents=args.max_agents,
        profile=args.profile,
        deadline_s=args.deadline_s,
    )
    services = Services(
        args.gateway,
        args.search,
        args.coordinator,
        args.coordinator_model,
        args.coordinator_temperature,
        None if args.coordinator_seed < 0 else args.coordinator_seed,
        args.coordinator_backend,
    )
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    kinds = {v: variant_def(v).kind for v in variants}
    try:
        overrides = parse_set(args.set or [])
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    for v in sorted(variants, key=lambda v: KIND_ORDER[kinds[v]]):
        await run_variant(
            spec, v, ds, services, args.concurrency, args.limit, args.retry_failed, args.c_matched, overrides
        )
    print(build_report(args.experiment))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(prog="sid-eval")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("datasets", nargs="*", choices=DATASETS)

    r = sub.add_parser("run")
    r.add_argument("--experiment", required=True)
    r.add_argument("--dataset", required=True, choices=DATASETS)
    r.add_argument("--slice", required=True)
    r.add_argument(
        "--variants", default="A,B", help=f"names from configs/variants.yaml {list(ALL_VARIANTS)} or C-matched:<variant>"
    )
    r.add_argument(
        "--set",
        action="append",
        metavar="KEY=VALUE",
        help="override a variant setting, e.g. collab.delivery=round_start, spawn.max_agents=2 (repeatable)",
    )
    r.add_argument("--max-agents", type=int, default=3, help="cap on agents per query, root included")
    r.add_argument("--profile", default="reference", choices=["reference", "recall20"])
    r.add_argument("--deadline-s", type=float, default=None)
    r.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="queries in flight (default 2; team variants: slots // max_agents, which is also the limit)",
    )
    r.add_argument("--limit", type=int, default=None, help="first N queries of the slice")
    r.add_argument(
        "--retry-failed",
        action="store_true",
        help="re-run queries that raised or lost workers to infrastructure (gateway, coordinator, search-svc "
        "outages); model failures stand",
    )
    r.add_argument(
        "--c-matched",
        choices=["derive", "run"],
        default="derive",
        help="derive: RRF over C's first k workers (no extra compute); run: fresh replicate runs",
    )
    r.add_argument("--gateway", default="http://127.0.0.1:8200")
    r.add_argument("--search", default="http://127.0.0.1:8100")
    r.add_argument("--coordinator", default="http://127.0.0.1:8001/v1")
    r.add_argument("--coordinator-model", default="qwen3-4b-instruct-2507")
    r.add_argument(
        "--coordinator-temperature",
        type=float,
        default=0.0,
        help="Track B's trained coordinator (TB-coord) is scored at the evaluation temperature",
    )
    r.add_argument("--coordinator-seed", type=int, default=0, help="-1 sends no seed")
    r.add_argument(
        "--coordinator-backend", choices=["llamacpp", "openai"], default="llamacpp", help="openai: vLLM (no cache_prompt)"
    )

    rep = sub.add_parser("report")
    rep.add_argument("--experiment", required=True)

    pub = sub.add_parser("publish", help="assemble runs/stage1_report.md")
    pub.add_argument("--heldout", default="bcp-heldout-100")
    pub.add_argument("--dev", default="bcp-dev")

    cmp = sub.add_parser("compare", help="per-query and mean Recall@10 / nDCG@10 with a paired bootstrap")
    cmp.add_argument("specs", nargs="+", help="experiment:variant; later specs are compared with the first")
    cmp.add_argument("--out", default=None, help="also write the table to this file")

    prog = sub.add_parser("progress", help="done/total, failures, ETA, service health")
    prog.add_argument("--experiment", required=True)

    ast = sub.add_parser("astra", help="external baseline: Codex + GPT with only the local BM25 tool")
    ast.add_argument("--experiment", required=True)
    ast.add_argument("--dataset", required=True, choices=DATASETS)
    ast.add_argument("--slice", required=True)
    ast.add_argument("--modes", default="astra-1,astra-n,astra-closed")
    ast.add_argument("--model", default="gpt-6.1-sol")
    ast.add_argument("--effort", default="high")
    ast.add_argument("--max-searches", type=int, default=70, help="per agent (T-Search on dev: median 48, p90 69)")
    ast.add_argument("--max-agents", type=int, default=3, help="total agents in astra-n, counting the root")
    ast.add_argument("--deadline-s", type=float, default=1800.0)
    ast.add_argument("--concurrency", type=int, default=3)
    ast.add_argument("--limit", type=int, default=None)
    ast.add_argument("--retry-failed", action="store_true", help="re-run failed runs (invalid runs stand)")

    size = sub.add_parser("slice-size", help="number of queries in a slice")
    size.add_argument("--dataset", required=True)
    size.add_argument("--slice", required=True)

    traj = sub.add_parser("export-trajectories", help="one JSONL record per agent: prompts, outputs, usage, rewards")
    traj.add_argument("spec", help="experiment:variant")
    traj.add_argument("--out", default=None, help="default runs/<experiment>/<variant>/trajectories.jsonl")
    traj.add_argument("--for-training", action="store_true", help="refuse eval_only datasets (BrowseComp-Plus)")

    tel = sub.add_parser("telemetry", help="context, output budget, speed, slot and memory summary of gateway telemetry")
    tel.add_argument("--dir", default=None, help="default runs/telemetry")
    tel.add_argument("--since", default=None, metavar="YYYY-MM-DD", help="only files from this day on")
    tel.add_argument("--experiment", default=None, help="only this experiment's calls, agents and leases")
    tel.add_argument("--out", default=None, help="also write the summary to this file")

    res = sub.add_parser("research", help="experiment records for the paper (research/)")
    res_sub = res.add_subparsers(dest="research_cmd", required=True)
    rec = res_sub.add_parser("record", help="rebuild research/records/<exp>.json and .md, and the index")
    which = rec.add_mutually_exclusive_group(required=True)
    which.add_argument("--experiment")
    which.add_argument("--all", action="store_true", help="every experiment with research/experiments/<exp>.yaml")
    which.add_argument("--match", metavar="GLOB", help="designed and runs/ experiments matching GLOB, e.g. 'track-b-*'")
    res_sub.add_parser("index", help="rebuild research/index.md from the records")
    res_sub.add_parser("paper", help="assemble research/paper/build/paper.md from sections and generated tables")
    res_sub.add_parser("schema", help="export the record JSON Schema to research/schema/")

    args = parser.parse_args()
    if args.cmd == "prepare":
        _prepare(args.datasets)
    elif args.cmd == "run":
        # A stop (launchd bootout, ops/stage1_run.sh) cancels in-flight queries like Ctrl-C; they
        # resume from their checkpoints on the next run.
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            asyncio.run(_run(args))
        except KeyboardInterrupt:
            logging.getLogger("sid_eval").warning("interrupted; unfinished queries resume on the next run")
            raise SystemExit(130) from None
    elif args.cmd == "report":
        print(build_report(args.experiment))
    elif args.cmd == "publish":
        from .publish import publish

        print(publish(args.heldout, args.dev))
    elif args.cmd == "compare":
        from .compare import build_compare

        text = build_compare(args.specs)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
        print(text)
    elif args.cmd == "progress":
        from .progress import write_progress

        print(write_progress(args.experiment))
    elif args.cmd == "astra":
        from .astra import AstraSpec, build_summary, run_astra

        spec = AstraSpec(
            experiment_id=args.experiment,
            dataset=args.dataset,
            slice=args.slice,
            model=args.model,
            effort=args.effort,
            max_searches=args.max_searches,
            max_agents=args.max_agents,
            deadline_s=args.deadline_s,
        )
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        asyncio.run(run_astra(spec, modes, load_dataset(args.dataset), args.concurrency, args.limit, args.retry_failed))
        print(build_summary(args.experiment))
    elif args.cmd == "slice-size":
        print(len(load_slice(args.dataset, args.slice)[0]))
    elif args.cmd == "export-trajectories":
        from .trajectories import export_trajectories

        path, stats = export_trajectories(args.spec, Path(args.out) if args.out else None, args.for_training)
        print(f"{path}: {stats}")
    elif args.cmd == "telemetry":
        from .telemetry import DEFAULT_DIR, build_telemetry_report

        text = build_telemetry_report(Path(args.dir) if args.dir else DEFAULT_DIR, args.since, args.experiment)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
        print(text)
    elif args.cmd == "research":
        from . import research

        if args.research_cmd == "record":
            if args.match:
                exps = research.matching_experiments(args.match)
            else:
                exps = research.designed_experiments() if args.all else [args.experiment]
            for exp in exps:
                try:
                    print(research.write_record(exp))
                except FileNotFoundError:
                    print(f"{exp}: no runs yet (planned)")
            research.write_index()
        elif args.research_cmd == "index":
            print(research.write_index())
        elif args.research_cmd == "paper":
            print(research.build_paper())
        else:
            for path in research.export_schema():
                print(path)


if __name__ == "__main__":
    main()
