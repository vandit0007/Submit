.PHONY: test run lock docker-build docker-run

PYTHON ?= python3

lock:
	pip-compile --generate-hashes --extra=dev pyproject.toml -o requirements.txt

test:
	$(PYTHON) -m pytest -v

run:
	$(PYTHON) -m src.main

docker-build:
	docker build -t apms:latest .

docker-run:
	docker run --rm --network none apms:latest
