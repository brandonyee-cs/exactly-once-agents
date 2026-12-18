#!/bin/bash
cd ~/resume-projects/exactly-once-agents
export PYTHONPATH=. AGENT_TASK=open
while ! grep -q POLISH_B_DONE results/polish_b.log; do sleep 15; done
~/resume-projects/.venv/bin/python -u -m replay.regen --backend hf --cond X1 --capture results/capture_open_llama.json --out results/e3o_X1.json --threads 4 --n 50
echo B3_DONE
