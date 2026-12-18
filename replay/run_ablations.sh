#!/bin/bash
cd ~/resume-projects/exactly-once-agents
export PYTHONPATH=.
PY=~/resume-projects/.venv/bin/python
G15=$(cat data/gguf15_path.txt)
t() { date +%s; }
T0=$(t)
# Run A: open task, Qwen2.5-1.5B Q8_0
export AGENT_TASK=open
$PY -u -m replay.capture --backend llamacpp --threads 4 --gguf $G15 --out results/capture_open_llama15.json > results/capture_open_llama15.log 2>&1
$PY -u -m replay.regen --backend llamacpp --cond R0 --capture results/capture_open_llama15.json --out results/e3o15_R0.json --threads 3 --n 150 --gguf $G15 > results/e3o15_R0.log 2>&1
echo "A_R0_DONE $(( $(t)-T0 ))s"
AGENT_REPREFILL=1 $PY -u -m replay.capture --backend llamacpp --threads 4 --gguf $G15 --out results/capture_open_reprefill15.json > results/capture_open_reprefill15.log 2>&1
$PY -u -m replay.regen --backend llamacpp --cond R0 --capture results/capture_open_reprefill15.json --out results/e3o15_RP0.json --threads 3 --n 150 --gguf $G15 > results/e3o15_RP0.log 2>&1
echo "A_RP0_DONE $(( $(t)-T0 ))s"
unset AGENT_TASK
# Run B: tool task, 0.5B, no grammar
$PY -u -m replay.capture_nogrammar --backend llamacpp --threads 4 --out results/capture_nogrammar.json > results/capture_nogrammar.log 2>&1
$PY -u -m replay.regen_nogrammar --backend llamacpp --cond R0 --capture results/capture_nogrammar.json --out results/e3_nogrammar_R0.json --threads 4 --n 150 > results/e3_nogrammar_R0.log 2>&1
echo "B_DONE $(( $(t)-T0 ))s"
