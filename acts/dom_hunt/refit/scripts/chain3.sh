#!/bin/bash
# Box chain 3: once the row-36 score is in, stop chain 2 and score more rows and settings of the variance-ratio recipe.
set -uo pipefail
cd /root/ortho
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
PY=.venv/bin/python
L=/root/hunt_logs
step() { echo "$(date -u +%T) $1" | tee -a $L/chain3.log; }
$PY dom_hunt_save.py > $L/save2.log 2>&1 || { step "save2 FAILED"; exit 1; }
$PY - <<'PYEOF'
from pathlib import Path
s = Path("train_vector.py").read_text()
for a, b in [("TRAIN = True\n", "TRAIN = False\n"), ("NEUTRAL_HELD_EVERY = 1 ", "NEUTRAL_HELD_EVERY = 4 "), ('COMPARE = ["grader_kto"]', 'COMPARE = ["mbpp_hunt_vr52", "mbpp_hunt_vr56", "mbpp_hunt_vr60", "mbpp_hunt_vr48_s01", "mbpp_hunt_vr48_2"]'), ('NAME = "mbpp_kto"', 'NAME = "mbpp_hunt_vr44"'), ('f"{NAME}_compare.json"', 'f"{NAME}_compare_s4.json"')]:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
Path("screen_s4.py").write_text(s)
PYEOF
until grep -a -q "mbpp_hunt_vr36 at its own pin" $L/screen_s3.log; do sleep 2; done
tmux kill-session -t stopper; tmux kill-session -t chain2
sleep 1
for p in $(ps -eo pid,args | awk '/screen_s3.py/ && !/awk/ {print $1}'); do kill $p; done
sleep 8
step "screen s4"; $PY screen_s4.py > $L/screen_s4.log 2>&1 || step "screen s4 FAILED"
step "CHAIN3_DONE"
