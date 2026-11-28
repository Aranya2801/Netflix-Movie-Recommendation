.PHONY: all audit experiments figures test app

all: audit experiments figures

audit:
	python scripts/analyze_data.py

experiments:
	python scripts/run_experiments.py --seeds 5

figures:
	python scripts/make_figures.py

test:
	pytest -q

app:
	streamlit run app/streamlit_app.py
