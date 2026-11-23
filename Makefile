SHELL := /bin/bash
export JAVA_HOME ?= $(CURDIR)/tools/jdk/Contents/Home

PROJECTS := contracts services/search services/gateway orchestrator evaluation training

.PHONY: setup artifacts lock sync data data-trackb up down status serve-model searchswarm wideseek test smoke pilot bench bench-start bench-stop bench-status progress

setup: artifacts sync lock data

artifacts:
	serving/fetch_artifacts.sh

lock:
	python3 serving/write_models_lock.py

sync:
	@for p in $(PROJECTS); do echo "== $$p"; uv sync --project $$p --python 3.12 --all-groups || exit 1; done

data:
	uv run --project services/search sid-search prepare-scifact
	uv run --project services/search sid-search prepare-bcp
	uv run --project evaluation sid-eval prepare

# Track B data (docs/track-b/README.md): wiki18 (11 GB download, ~25 GB extracted), then the open
# question sets, whose gold passages are fetched from a running search-svc serving wiki18-v1.
data-trackb:
	uv run --project services/search sid-search prepare-wiki18
	@curl -sf localhost:8100/corpora | grep -q wiki18-v1 || { echo "(re)start search-svc so it loads wiki18-v1 (make down && make up), then re-run"; exit 1; }
	uv run --project evaluation sid-eval prepare opendev opentrain

up:
	process-compose up --detached --tui=false
	@echo "waiting for gateway readiness"; until curl -sf localhost:8200/readyz >/dev/null; do sleep 5; done; echo ready

down:
	process-compose down

status:
	@curl -s localhost:8200/v1/slots; echo; curl -s localhost:8100/corpora | head -c 600; echo

# Swap the worker model: make serve-model MODEL=searchswarm (profiles in serving/models/).
# Restarts the stack; unattended runs need SERVE_MODEL in their env file to keep the choice.
serve-model:
	@test -f serving/models/$(MODEL).env || { echo "MODEL must name a serving/models/<MODEL>.env profile"; exit 1; }
	-process-compose down
	SERVE_MODEL=$(MODEL) $(MAKE) up
	@curl -s localhost:8200/v1/info | python3 -c "import json,sys; i=json.load(sys.stdin); print('serving', i['llm'].get('model_alias'), 'slots', i['slots'])"

searchswarm:
	serving/fetch_searchswarm.sh

wideseek:
	serving/fetch_wideseek.sh

test:
	@for p in $(PROJECTS); do \
	  if [ -d $$p/tests ]; then echo "== $$p"; uv run --project $$p --all-groups pytest -q $$p/tests || exit 1; fi; \
	done

smoke:
	uv run --project evaluation sid-eval run --experiment smoke-scifact --dataset scifact --slice smoke --variants A,B

pilot:
	uv run --project evaluation sid-eval run --experiment pilot-bcp --dataset bcp --slice pilot --variants A,B

bench:
	uv run --project evaluation sid-eval run --experiment bench-dev --dataset bcp --slice dev --variants A,B,C,D1,C-matched,D2
	uv run --project evaluation sid-eval report --experiment bench-dev

# Unattended run as a launchd job (survives Cursor quitting). Settings: EXPERIMENT, SLICE and the
# optional ones in ops/stage1_run.sh; with none given, bench-start resumes the last run.
bench-start:
	ops/stage1.sh start

bench-stop:
	ops/stage1.sh stop

bench-status:
	ops/stage1.sh status

progress:
	@exp=$${EXPERIMENT:-$$(. logs/launchd/stage1.env 2>/dev/null; echo $$EXPERIMENT)}; \
	  test -n "$$exp" || { echo "set EXPERIMENT"; exit 1; }; \
	  uv run --project evaluation sid-eval progress --experiment $$exp
