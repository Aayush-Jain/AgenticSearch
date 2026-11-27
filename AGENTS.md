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

## Track B (RL of Qwen3-4B swarms on a Linux GPU)

These rules apply to `training/`, `ops/trackb/`, `ops/colab/`, `configs/trackb.yaml`,
`configs/agents/qwen4b-tb*.yaml`, `configs/prompts/trackb/`, `research/experiments/track-b-*.yaml` and
`serving/*lora*`.

- Read `docs/track-b/README.md` first. It covers the arms, the host roles, the runbooks
  (`ops/trackb/host/trackb.sh` for a dedicated Linux GPU host, `ops/colab/colab_rl.sh` for Colab RL, and
  `ops/colab/colab.sh` for Colab `llama.cpp` evaluation), checkpoint storage and the caveats.
- Host roles:
  - the local controller host handles implementation, tests, dataset preparation, SSH orchestration, and verified checkpoint storage;
  - the Linux GPU host runs RL and `vLLM` evaluations;
  - the Colab GPU VM runs the `llama.cpp` reference rows (T-Search rows 11-14 and `llama.cpp` scores of the 4B rows) or optional Drive-backed RL sessions.
- Track B uses open datasets only, with no BCP data anywhere; Google is a third party, so none goes to Colab
  either. Never push `models/`, `tools/`, venvs, `runs/`, `ops/colab/rclone.conf`, or `ops/trackb/host/remote.env` to remote hosts.
- Write or update `research/experiments/track-b-<x>.yaml` before each GPU or Colab launch.
- ART is imported only in `training/src/sid_train/art_api.py`. On the GPU host, call
  `training/.venv/bin/sid-train`, never `uv run --project training`: that would undo bootstrap's ART install.
- `configs/trackb.yaml` is frozen per arm. A changed value needs a new arm name.
- Warm starts are never redone or deleted. Prune only checkpoints verified locally (`sid-train verify`).
- Changes to `training/` keep `uv run --project training --all-groups pytest -q training/tests` green. These
  tests need no ART and no GPU.
