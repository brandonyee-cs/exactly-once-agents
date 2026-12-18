#!/bin/bash
cd ~/resume-projects/exactly-once-agents
export PYTHONPATH=.
PY=~/resume-projects/.venv/bin/python
C=results/capture_llama.json
$PY -u -m replay.regen --backend llamacpp --cond R1 --capture $C --out results/e3_llama_R1.json --threads 2 --n 150
$PY -u -m replay.regen --backend llamacpp --cond R3 --capture $C --out results/e3_llama_R3.json --threads 4 --n 150 --n-batch 32 --ubatch 32
$PY -u -m replay.regen --backend llamacpp --cond R2 --capture $C --out results/e3_llama_R2.json --threads 1 --n 40
$PY -u -m replay.regen --backend llamacpp --cond R0 --capture $C --out results/e3_llama_R0.json --threads 4 --n 150
$PY -u -m replay.regen --backend llamacpp --cond R5 --capture $C --out results/e3_llama_R5.json --threads 4 --n 60
$PY -u -m replay.regen --backend llamacpp --cond R4 --capture $C --out results/e3_llama_R4.json --threads 4 --rebuild-slices 15
echo MATRIX_DONE
