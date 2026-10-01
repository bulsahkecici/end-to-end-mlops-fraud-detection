.PHONY: install lint format typecheck test coverage \
        train-smoke train-ieee promote deploy deployment-status rollback serve \
        docker-build docker-up docker-down smoke-test production-e2e drift-report \
        venv up down

PYTHON ?= python3.11
VENV ?= .venv
VENV_PYTHON := $(VENV)/bin/python

# Windows (PowerShell) users: these targets are thin wrappers over plain
# Python/pip/docker commands. If `make` isn't available, run the command on
# the right-hand side of each target directly, e.g.:
#   python -m pip install -r requirements-dev.txt   (install)
#   python -m pytest                                (test)
#   python -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000   (serve)

$(VENV_PYTHON):
	$(PYTHON) -m venv $(VENV)

venv: $(VENV_PYTHON)

install: venv
	$(VENV_PYTHON) -m pip install -r requirements-dev.txt

lint:
	$(VENV_PYTHON) -m ruff check src tests

format:
	$(VENV_PYTHON) -m black src tests
	$(VENV_PYTHON) -m ruff check --fix src tests

typecheck:
	$(VENV_PYTHON) -m mypy src

test:
	$(VENV_PYTHON) -m pytest

coverage:
	$(VENV_PYTHON) -m pytest --cov=src --cov-report=term-missing

train-smoke:
	$(VENV_PYTHON) -m src.modeling.train --data-source synthetic --n-synthetic 4000

train-ieee:
	$(VENV_PYTHON) -m src.modeling.train --data-source ieee

promote:
	$(VENV_PYTHON) -m src.registry.promote

deploy:
	$(VENV_PYTHON) -m src.deployment.lifecycle deploy

deployment-status:
	$(VENV_PYTHON) -m src.deployment.lifecycle inspect

rollback:
	$(VENV_PYTHON) -m src.deployment.lifecycle rollback

serve:
	$(VENV_PYTHON) -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000

docker-build:
	docker build -f Dockerfile.api -t ieee-fraud-api:local .

docker-up:
	docker compose --profile local-lite up -d --build mlflow

docker-down:
	docker compose --profile local-lite down
	docker compose --profile production-like down

smoke-test:
	$(VENV_PYTHON) scripts/validate_e2e.py

production-e2e:
	$(VENV_PYTHON) scripts/validate_production_e2e.py

drift-report:
	$(VENV_PYTHON) -m src.monitoring.drift --synthetic

# Aliases kept for backwards compatibility with the original Makefile.
up: docker-up
down: docker-down
