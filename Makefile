.PHONY: setup theory env-test sim analyze paper all clean

setup:
	uv sync

# Sanity-check the pure-math EGT predictions for all 5 regimes (no LLM calls).
theory:
	uv run python -m src.egt

# Smoke-test the shared environment for 1 step (no LLM calls).
env-test:
	uv run python -m src.environment

# Run the full experiment sweep (LLM calls — needs XAI_API_KEY).
sim:
	uv run python -m src.experiments

# Generate figures from results/runs.parquet.
analyze:
	uv run python -m src.analysis

# Build the PDF.
paper:
	cd paper && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex

all: theory sim analyze paper

clean:
	rm -rf results/cache
	rm -f results/*.json results/*.jsonl results/*.parquet results/*.csv
	rm -f figures/*.png figures/*.pdf
	rm -rf __pycache__ src/__pycache__
	rm -f paper/*.aux paper/*.log paper/*.out paper/*.toc paper/*.bbl paper/*.blg paper/*.synctex.gz paper/*.fdb_latexmk paper/*.fls
	rm -f .DS_Store
