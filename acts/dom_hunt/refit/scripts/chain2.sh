#!/bin/bash
# Box chain 2: waits for chain 1, then the second batch of held-out comparisons.
set -uo pipefail
cd /root/ortho
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
PY=.venv/bin/python
L=/root/hunt_logs
step() { echo "$(date -u +%T) $1" | tee -a $L/chain2.log; }
until grep -q CHAIN1_DONE $L/chain1.log; do sleep 5; done
$PY mkscreen2.py >> $L/chain2.log 2>&1 || { step "mkscreen2 FAILED"; exit 1; }
for tag in ${TAGS:-domk add36 s3 add10}; do step "screen $tag"; $PY screen_$tag.py > $L/screen_$tag.log 2>&1 || step "screen $tag FAILED"; done
step "CHAIN2_DONE"
