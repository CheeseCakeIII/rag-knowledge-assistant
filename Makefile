.PHONY: help setup run lint test eval docker-up docker-down

help:
	@echo "Targets:"
	@echo "  setup       - install deps (dev + ui + openai optional)"
	@echo "  run         - run API locally"
	@echo "  ui          - run Streamlit locally"
	@echo "  lint        - ruff"
	@echo "  test        - pytest"
	@echo "  eval        - run evaluation script"
	@echo "  docker-up   - start stack (qdrant + api + ui)"
	@echo "  docker-down - stop stack"

setup:
	pip install -e ".[dev,ui,openai]"

run:
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

ui:
	streamlit run ui/streamlit_app.py

lint:
	ruff check .

test:
	pytest -q

eval:
	python eval/run_eval.py

docker-up:
	docker compose up --build

docker-down:
	docker compose down -v
