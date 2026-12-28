.PHONY: setup format lint types scan test check build figures

setup:
	uv sync --locked

format:
	uv run --locked ruff check --fix .
	uv run --locked ruff format .

lint:
	uv run --locked ruff check .
	uv run --locked ruff format --check .

types:
	uv run --locked pyrefly check

scan:
	SKYLOS_NO_TELEMETRY=1 uv run --locked skylos . --exclude .skylos/cache -a --gate --no-upload --no-clipboard --format concise

test:
	uv run --locked pytest -n auto

check: lint types scan test

build:
	rm -rf dist
	uv build

figures:
	rm -rf out/figures
	uv run --locked python examples/refund_desk.py out/figures > /dev/null
	cd examples && uv run --locked heldfixed frontier ../out/figures --usecase refund_desk > ../docs/frontier.svg
	cd examples && uv run --locked heldfixed failures ../out/figures --usecase refund_desk > ../docs/failures.svg
