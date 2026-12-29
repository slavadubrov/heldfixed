.DEFAULT_GOAL := help
.PHONY: help setup example format lint types scan test check figures simulate build

help: ## List the targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z0-9_-]+:.*## / {printf "  %-10s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Install the locked dependencies
	uv sync --locked

example: ## Evaluate three simulated harnesses: no API key, one second
	uv run --locked --no-dev python examples/refund_desk.py

# ---- Checks -------------------------------------------------------------------

format: ## Sort imports, apply safe fixes, format
	uv run --locked ruff check --fix .
	uv run --locked ruff format .

lint: ## Ruff
	uv run --locked ruff check .
	uv run --locked ruff format --check .

types: ## Pyrefly
	uv run --locked pyrefly check

scan: ## Skylos: secrets, security findings, vulnerable dependencies
	SKYLOS_NO_TELEMETRY=1 uv run --locked skylos . -a --gate --no-upload --no-clipboard --format concise

test: ## Unit tests; they also run the code of README.md and docs/guide.md
	uv run --locked pytest -n auto

check: lint types scan test ## Everything above; run it before a commit

# ---- Documentation and release ------------------------------------------------

figures: ## Draw docs/frontier.svg and docs/failures.svg from the example
	rm -rf out/figures
	uv run --locked python examples/refund_desk.py out/figures > /dev/null
	cd examples && uv run --locked heldfixed frontier ../out/figures --usecase refund_desk > ../docs/frontier.svg
	cd examples && uv run --locked heldfixed failures ../out/figures --usecase refund_desk > ../docs/failures.svg

simulate: ## Print the simulation tables of docs/decisions.md, 25 seconds
	uv run --locked python docs/simulate.py

build: ## Build the package into dist/
	rm -rf dist
	uv build
