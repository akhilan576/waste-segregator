PY ?= .venv/bin/python
PORT ?= 7860
MODEL ?= model/model.keras

.PHONY: help setup data train eval app serve test lint docker-build docker-run verify smoke

help:
	@echo "setup        create venv and install dev requirements"
	@echo "data         split TrashNet into train/val/test"
	@echo "train        two-stage transfer learning"
	@echo "eval         full test report + Grad-CAM grid"
	@echo "promote      copy evaluated checkpoint into model/ + model card"
	@echo "app          run the Gradio UI (development)"
	@echo "serve        run FastAPI + Gradio (production entrypoint)"
	@echo "test         pytest"
	@echo "lint         ruff"
	@echo "docker-build build the production image"
	@echo "docker-run   run the image on $(PORT)"
	@echo "smoke        hit /healthz and /predict on localhost:$(PORT)"
	@echo "verify       lint + test + docker build (pre-deploy gate)"

setup:
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements-dev.txt

data:
	$(PY) src/prepare_data.py --force

train:
	$(PY) src/train.py

eval:
	$(PY) src/evaluate.py

promote:
	$(PY) scripts/promote_model.py

app:
	$(PY) src/app.py

serve:
	PYTHONPATH=src $(PY) -m uvicorn serve:api --host 0.0.0.0 --port $(PORT)

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests scripts

docker-build:
	docker build -t waste-sorter:latest .

docker-run:
	docker run --rm -p $(PORT):7860 waste-sorter:latest

smoke:
	$(PY) scripts/smoke_test.py --url http://127.0.0.1:$(PORT)

verify: lint test docker-build
