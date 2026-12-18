#!/bin/bash
cd ~/resume-projects/exactly-once-agents
export PYTHONPATH=.
PY=~/resume-projects/.venv/bin/python
while ! grep -q HF_MATRIX_DONE results/e3_hf.log; do sleep 20; done
$PY -u -m replay.regen --backend hf --cond X1 --capture results/capture_llama.json --out results/e3_hf_X1.json --threads 3 --n 150
$PY -u -m replay.regen --backend hf --cond T0 --capture results/capture_hf.json --out results/e3_hf_T0.json --threads 3 --n 100
echo EXTRA_DONE
