#!/bin/bash
# Box chain 2, after chain 1: harvest the Qwen3.8 Max fake-character set, fit and save its directions, score them on the held-out MBPP pairs.
set -uo pipefail
cd /root/ortho
export PYTHONUNBUFFERED=1 HF_HOME=/root/.cache/huggingface HF_TOKEN=$(grep -oP 'HF_TOKEN="?\K[^"]+' .env)
PY=.venv/bin/python
L=/root/logs
step() { echo "$(date -u +%T) $1" | tee -a $L/chain2.log; }
step "waiting for chain 1"
until grep -q -E "CHAIN_DONE|FAILED" $L/chain.log; do sleep 5; done
step "prep";    $PY dom_hunt.py prep synth_qmax > $L/prep2.log 2>&1 || { step "prep FAILED"; exit 1; }
step "harvest"; $PY dom_hunt.py harvest synth_qmax > $L/harvest2.log 2>&1 || { step "harvest FAILED"; exit 1; }
step "save";    $PY dom_hunt_new_save.py > $L/save2.log 2>&1 || { step "save FAILED"; exit 1; }
$PY mkscreen2.py >> $L/chain2.log 2>&1 || { step "mkscreen2 FAILED"; exit 1; }
step "screen";  $PY screen_qmax.py > $L/screen2.log 2>&1 || { step "screen FAILED"; exit 1; }
step "CHAIN2_DONE"
