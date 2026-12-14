#!/bin/bash
# Box chain: prep and harvest the constructed sets (test-split tasks already dropped), fit and save the directions, score them on the held-out MBPP pairs.
set -uo pipefail
cd /root/ortho
export PYTHONUNBUFFERED=1 HF_HOME=/root/.cache/huggingface HF_TOKEN=$(grep -oP 'HF_TOKEN="?\K[^"]+' .env)
PY=.venv/bin/python
L=/root/logs
SETS="synth_ds prefill_start prefill_mid persona_prompt persona_text branch"
step() { echo "$(date -u +%T) $1" | tee -a $L/chain.log; }
step "waiting for uv sync and the weights"
until grep -q "UVSYNC_EXIT" $L/uvsync.log && grep -q "DL_EXIT" $L/dl.log; do sleep 5; done
grep -q "UVSYNC_EXIT 0" $L/uvsync.log && grep -q "DL_EXIT 0" $L/dl.log || { step "setup FAILED"; exit 1; }
step "prep";    $PY dom_hunt.py prep $SETS > $L/prep.log 2>&1 || { step "prep FAILED"; exit 1; }
step "harvest"; $PY dom_hunt.py harvest $SETS > $L/harvest.log 2>&1 || { step "harvest FAILED"; exit 1; }
step "save";    $PY dom_hunt_new_save.py > $L/save.log 2>&1 || { step "save FAILED"; exit 1; }
$PY mkscreen.py >> $L/chain.log 2>&1 || { step "mkscreen FAILED"; exit 1; }
step "screen";  $PY screen_new.py > $L/screen.log 2>&1 || { step "screen FAILED"; exit 1; }
step "CHAIN_DONE"
