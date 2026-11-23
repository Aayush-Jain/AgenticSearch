# Notes for coding agents

For any coding agent working in this folder (Codex, Claude Code, Cursor, Gemini CLI or another). These are
the rules for every change. `README.md` describes the system; `research/experiment_plan.md` holds the plan
and the decisions behind it. When a request conflicts with a rule here, ask the user.

## Always

- BrowseComp-Plus (BCP) is evaluation-only. Decrypted BCP data stays out of git and out of any tuning or RL
  prompt; RL and fine-tuning use open datasets only. Decrypted BCP queries may go to OpenAI only for the
  Astra pilot; any other third party needs the user's explicit approval.
- The 100-query held-out BCP run needs the user's explicit approval.
- Every benchmark run and every GPU launch needs the user's go. Don't interrupt a running run, and don't edit
  `ops/stage1_run.sh` while one is active.
- The B/C/D harness stays pinned and unchanged (`t-search-harness@997a0ba`). No production test hooks.
- `make test` stays green. Old run manifests and research records keep validating.
- Commit or push only when the user asks.

## Experiment logging

`.cursor/rules/experiment-logging.mdc` is plain markdown and applies to every agent, not only Cursor:

- write the design file `research/experiments/<exp>.yaml` before a launch;
- never put query, answer or document text under `research/`;
- fill `verdict` and `findings` after the run.

## Track B (RL of Qwen3-4B swarms on a rented GPU)

These rules apply to `training/`, `ops/trackb/`, `configs/trackb.yaml`, `configs/agents/qwen4b-tb*.yaml`,
`configs/prompts/trackb/`, `research/experiments/track-b-*.yaml` and `serving/*lora*`.

- Read `docs/track-b/README.md` first. It covers the arms, the machines, the runbook
  (`ops/trackb/air/trackb.sh`), checkpoint storage and the caveats.
- There are three machines:
  - the M5 Pro Mac does implementation, data and the T-Search rows, and never talks to the GPU box;
  - the MacBook Air only controls the box over ssh;
  - the GPU box runs every 4B model.
- Track B uses open datasets only, with no BCP data anywhere. Never push `models/`, `tools/`, venvs, `runs/`
  or `ops/trackb/air/remote.env` to the box.
- Write or update `research/experiments/track-b-<x>.yaml` before each GPU launch.
- ART is imported only in `training/src/sid_train/art_api.py`. On the box, call
  `training/.venv/bin/sid-train`, never `uv run --project training`: that would undo bootstrap's ART install.
- `configs/trackb.yaml` is frozen per arm. A changed value needs a new arm name.
- Warm starts are never redone or deleted. Prune only checkpoints the Air has verified (`sid-train verify`).
- Changes to `training/` keep `uv run --project training --all-groups pytest -q training/tests` green. These
  tests need no ART and no GPU.
