PY ?= python
export PYTHONPATH := .

setup:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) tests/test_crash_points.py

killtest:
	$(PY) -m inject.scripted_arm k1
	$(PY) -m analysis.rates k1

e1 e2:
	$(PY) -m inject.scripted_arm $@

e3:
	$(PY) -m replay.capture --backend llamacpp --threads 4 --out results/capture_llama.json
	$(PY) -m replay.capture --backend hf --slices 20 --threads 3 --out results/capture_hf.json
	bash replay/run_llama_matrix.sh
	bash replay/run_hf_matrix.sh
	bash replay/run_extra_matrix.sh

e4:
	$(PY) -m replay.e4 40 2 4

e6:
	$(PY) -m bench.cost

figures:
	$(PY) -m analysis.make_paper

paper: figures
	cd paper && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex
