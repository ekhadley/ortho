#!/bin/bash
# Box chain 1: harvest mbpp_base, refit the recipes without the test split, save the candidates, score them on the held-out pairs.
set -uo pipefail
cd /root/ortho
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
PY=.venv/bin/python
L=/root/hunt_logs; mkdir -p $L
step() { echo "$(date -u +%T) $1" | tee -a $L/chain1.log; }
step "harvest";  $PY dom_hunt.py harvest mbpp_base > $L/harvest.log 2>&1 || { step "harvest FAILED"; exit 1; }
step "analyze";  $PY dom_hunt_analyze.py label rollout_null covdiff set=mbpp_base > $L/analyze.log 2>&1 || { step "analyze FAILED"; exit 1; }
step "save";     $PY dom_hunt_save.py > $L/save.log 2>&1 || { step "save FAILED"; exit 1; }
$PY mkscreen.py >> $L/chain1.log 2>&1 || { step "mkscreen FAILED"; exit 1; }
for tag in s1 domgen domall; do step "screen $tag"; $PY screen_$tag.py > $L/screen_$tag.log 2>&1 || step "screen $tag FAILED"; done
step "CHAIN1_DONE"
