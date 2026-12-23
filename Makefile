.DEFAULT_GOAL := help
UV ?= uv

.PHONY: help install lint format typecheck test check hooks clean data audit bench segments decide leakbench results docs app reqs

help: ## List targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

install: ## Install locked dependencies
	$(UV) sync --locked --all-groups

lint: ## Lint and check formatting
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format: ## Auto-fix lint issues and format
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

typecheck: ## Static type check (strict on src/retention)
	$(UV) run pyright

test: ## Run tests with coverage gate
	$(UV) run pytest

check: lint typecheck test ## Everything CI runs

data: ## Fetch, verify and clean the dataset
	$(UV) run retention fetch
	$(UV) run retention clean

audit: ## Case 001: audit legacy and honest pipelines
	$(UV) run retention audit

bench: ## RetentionBench across all cutoffs
	$(UV) run retention bench

segments: ## Stable, self-named customer segments
	$(UV) run retention segments

decide: ## Contact policy, saved model and live scored list
	$(UV) run retention decide

leakbench: ## Measure what the Leakage Auditor catches (about 30 minutes)
	$(UV) run retention leakbench

results: audit bench segments decide ## Regenerate every published result except the leakage benchmark

docs: ## Build the documentation site; any broken link fails
	$(UV) run mkdocs build --strict

app: ## Open the dashboard
	$(UV) run --group app streamlit run app/streamlit_app.py

reqs: ## Regenerate requirements.txt (for Streamlit Community Cloud) from uv.lock
	$(UV) export --frozen --no-dev --group app --no-hashes --no-header -o requirements.txt

hooks: ## Install pre-commit hooks
	$(UV) run pre-commit install

clean: ## Remove caches
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov dist build site
