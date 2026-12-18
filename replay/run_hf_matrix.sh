#!/bin/bash
cd ~/resume-projects/exactly-once-agents
export PYTHONPATH=.
PY=~/resume-projects/.venv/bin/python
C=results/capture_hf.json
$PY -u -m replay.regen --backend hf --cond T0 --capture $C --out results/e3_hf_T0.json --threads 3 --n 80
$PY -u -m replay.regen --backend hf --cond T2 --capture $C --out results/e3_hf_T2.json --threads 3 --n 80 --batched
$PY -u -m replay.regen --backend hf --cond T1 --capture $C --out results/e3_hf_T1.json --threads 1 --n 40
$PY -u -m replay.regen --backend hf --cond T3 --capture $C --out results/e3_hf_T3.json --threads 3 --rebuild-slices 8
echo HF_MATRIX_DONE
