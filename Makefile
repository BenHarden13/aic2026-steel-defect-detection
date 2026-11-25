PYTHON ?= python

.PHONY: test lint figures clean

test:
	$(PYTHON) -m unittest discover -s tests -v

lint:
	$(PYTHON) -c "import json, pathlib, py_compile; [py_compile.compile(str(p), doraise=True) for p in sorted(pathlib.Path('.').rglob('*.py'))]; [json.loads(p.read_text(encoding='utf-8')) for p in sorted(pathlib.Path('configs').glob('*.json'))]; print('All Python and JSON checks passed.')"

figures:
	$(PYTHON) scripts/plot_analysis_figures.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
