# Makefile for Agentic RAG Chatbot

.PHONY: install ingest chat ui eval test clean help

# Default target
help:
	@echo "Available commands:"
	@echo "  make install    - Install dependencies"
	@echo "  make ingest     - Index the PDF document"
	@echo "  make chat       - Start CLI chat"
	@echo "  make chat-trace - Start CLI chat with execution trace"
	@echo "  make chat-mock  - Start CLI chat with mock LLM"
	@echo "  make ui         - Start Streamlit web UI"
	@echo "  make eval       - Run evaluation"
	@echo "  make eval-mock  - Run evaluation with mock LLM"
	@echo "  make test       - Run pytest tests"
	@echo "  make clean      - Clean generated files"

# Install dependencies
install:
	pip install -r requirements.txt

# Index document
ingest:
	python -m src.interfaces.cli ingest

ingest-force:
	python -m src.interfaces.cli ingest --force

# Chat interfaces
chat:
	python -m src.interfaces.cli chat

chat-trace:
	python -m src.interfaces.cli chat --trace

chat-mock:
	python -m src.interfaces.cli chat --mock

# Web UI
ui:
	streamlit run src/interfaces/streamlit_app.py

# Evaluation
eval:
	python -m eval.run

eval-mock:
	python -m eval.run --mock

# Testing
test:
	pytest -v

test-cov:
	pytest --cov=src --cov-report=html

# Cleanup
clean:
	rm -rf data/vectorstore
	rm -f data/bm25_index.pkl
	rm -rf eval/results
	rm -rf .pytest_cache
	rm -rf __pycache__
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
