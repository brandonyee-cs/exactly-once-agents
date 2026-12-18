#!/bin/bash
cd ~/resume-projects/exactly-once-agents
export PYTHONPATH=.
PY=~/resume-projects/.venv/bin/python
while ! grep -q "e4 open done" results/e4o.log; do sleep 15; done
export AGENT_TASK=open
$PY -u -m replay.regen --backend llamacpp --cond R0 --capture results/capture_open_reprefill.json --out results/e3o_RP0.json --threads 3 --n 150
$PY -m replay.e4 100 2 2 openre > results/e4r.log 2>&1
echo POLISH_B2_DONE
