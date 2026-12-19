.PHONY: install train train-synthetic evaluate serve test lint docker-build docker-run clean

install:
	pip install -e ".[dev]"

train:
	python scripts/train.py

train-synthetic:
	python scripts/train.py --synthetic

evaluate:
	python scripts/evaluate.py

serve:
	uvicorn credit_risk.api:app --reload --port 8000

test:
	pytest

lint:
	ruff check src scripts tests

docker-build:
	docker build -t credit-risk-api .

docker-run:
	docker run --rm -p 8000:8000 -v $(PWD)/models:/app/models credit-risk-api

clean:
	rm -rf .pytest_cache .ruff_cache data/synthetic data/processed/* models/* reports/*
