.PHONY: help check-env validate-configs lint security-scan test reproduce run purge-data clean

PYTHON ?= .venv/bin/python
ifeq ($(OS),Windows_NT)
  PYTHON := .venv/Scripts/python.exe
endif

help:
	@echo "GARVIS — GitHub Automated Repository Validation & Intelligence System"
	@echo "Your Repository. Our Intelligence."
	@echo "Targets:"
	@echo "  make check-env         Verify Python 3.12 runtime, D: cache isolation, and tool paths"
	@echo "  make validate-configs  Validate YAML taxonomy and training/priority schemas"
	@echo "  make lint              Run ruff linter and format check"
	@echo "  make security-scan     Run bandit static security scan on src/"
	@echo "  make test              Run pytest test suite"
	@echo "  make reproduce         Verify manifest and reproduce frozen CPU evaluation artifacts"
	@echo "  make run               Start local GARVIS FastAPI + Atelier Tactical Console"
	@echo "  make purge-data        Purge local runtime SQLite WAL database"

check-env:
	"$(PYTHON)" -m triage.cli check-env

validate-configs:
	"$(PYTHON)" -m triage.cli validate-configs

lint:
	"$(PYTHON)" -m ruff check src tests
	"$(PYTHON)" -m ruff format --check src tests

security-scan:
	"$(PYTHON)" -m bandit -r src/triage -c pyproject.toml

test:
	"$(PYTHON)" -m pytest

reproduce:
	"$(PYTHON)" -m triage.cli reproduce

run:
	"$(PYTHON)" -m triage.cli serve

purge-data:
	"$(PYTHON)" -m triage.cli purge-data

clean:
	"$(PYTHON)" -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in [pathlib.Path('.pytest_cache'), pathlib.Path('.ruff_cache')]]"
