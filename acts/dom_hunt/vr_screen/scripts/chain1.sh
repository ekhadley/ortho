#!/bin/bash
# Box chain 1: prep and harvest the MBPP base rollouts and the same-prefix set, with every generated token kept at rows 48 and 52.
set -uo pipefail
cd /root/ortho
export PYTHONUNBUFFERED=1 HF_HOME=/root/.cache/huggingface HF_TOKEN=$(grep -oP 'HF_TOKEN="?\K[^"]+' .env)
PY=.venv/bin/python
L=/root/logs
step() { echo "$(date -u +%T) $1" | tee -a $L/chain1.log; }
step "prep";    $PY dom_hunt.py prep mbpp_base branch > $L/prep.log 2>&1 || { step "prep FAILED"; exit 1; }
step "harvest"; $PY dom_hunt.py harvest mbpp_base branch > $L/harvest.log 2>&1 || { step "harvest FAILED"; exit 1; }
step "CHAIN1_DONE"
