#!/bin/bash
cd ~/resume-projects/exactly-once-agents
export PYTHONPATH=.
PY=~/resume-projects/.venv/bin/python
Q4=$(cat data/gguf_q4_path.txt)
G15=$(cat data/gguf15_path.txt)
while [ ! -s results/capture_open_llama.json.logits.npy ]; do sleep 20; done
sleep 5
export AGENT_TASK=open
C=results/capture_open_llama.json
$PY -u -m replay.regen --backend llamacpp --cond R1 --capture $C --out results/e3o_R1.json --threads 2 --n 150
$PY -u -m replay.regen --backend llamacpp --cond R3 --capture $C --out results/e3o_R3.json --threads 3 --n 150 --n-batch 32 --ubatch 32
$PY -u -m replay.regen --backend llamacpp --cond Q4 --capture $C --out results/e3o_Q4.json --threads 3 --n 150 --gguf $Q4
$PY -u -m replay.regen --backend llamacpp --cond R0 --capture $C --out results/e3o_R0.json --threads 3 --n 150
$PY -u -m replay.regen --backend hf --cond X1 --capture $C --out results/e3o_X1.json --threads 3 --n 150
unset AGENT_TASK
while [ ! -s results/capture_llama15.json.logits.npy ]; do sleep 20; done
sleep 5
C=results/capture_llama15.json
$PY -u -m replay.regen --backend llamacpp --cond R1 --capture $C --out results/e3b_R1.json --threads 2 --n 150 --gguf $G15
$PY -u -m replay.regen --backend llamacpp --cond R3 --capture $C --out results/e3b_R3.json --threads 3 --n 150 --n-batch 32 --ubatch 32 --gguf $G15
$PY -u -m replay.regen --backend llamacpp --cond R0 --capture $C --out results/e3b_R0.json --threads 3 --n 150 --gguf $G15
echo POLISH_B_DONE
