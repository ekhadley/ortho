#!/bin/bash
# Box chain 2, after the harvest: fit the variance-ratio controls, run the diagnostics, score the fits on the held-out MBPP pairs.
set -uo pipefail
cd /root/ortho
export PYTHONUNBUFFERED=1 HF_HOME=/root/.cache/huggingface HF_TOKEN=$(grep -oP 'HF_TOKEN="?\K[^"]+' .env)
PY=.venv/bin/python
L=/root/logs
step() { echo "$(date -u +%T) $1" | tee -a $L/chain2.log; }
step "waiting for the harvest"
until grep -q "CHAIN1_DONE\|FAILED" $L/chain1.log; do sleep 5; done
grep -q "CHAIN1_DONE" $L/chain1.log || { step "harvest FAILED"; exit 1; }
step "fit";     $PY dom_hunt_vr.py fit > $L/fit.log 2>&1 || { step "fit FAILED"; exit 1; }
step "diag";    $PY dom_hunt_vr.py diag > $L/diag.log 2>&1 || { step "diag FAILED"; exit 1; }
$PY mkscreen_vr.py >> $L/chain2.log 2>&1 || { step "mkscreen FAILED"; exit 1; }
step "screen";  $PY screen_vr.py > $L/screen.log 2>&1 || { step "screen FAILED"; exit 1; }
step "CHAIN2_DONE"
