.PHONY: audit test lint

audit:
	python -m src.data_loader --audit

test:
	pytest -q

lint:
	ruff check src tests
