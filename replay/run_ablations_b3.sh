#!/bin/bash
cd ~/resume-projects/exactly-once-agents
export PYTHONPATH=.
PY=~/resume-projects/.venv/bin/python
T0=$(date +%s)
$PY -u -m replay.capture_grammar_nospace --backend llamacpp --threads 4 --out results/capture_grammar_nospace.json > results/capture_grammar_nospace.log 2>&1
$PY -u -m replay.regen --backend llamacpp --cond R0 --capture results/capture_grammar_nospace.json --out results/e3_grammar_nospace_R0.json --threads 4 --n 150 > results/e3_grammar_nospace_R0.log 2>&1
echo "B3_DONE $(( $(date +%s)-T0 ))s"
