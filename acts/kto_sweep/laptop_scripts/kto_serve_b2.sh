#!/bin/bash
# when b2's result is on the second box: stop the worker, export b2's hook file, serve it there with the vision encoder, and check the served row against the screen
cd /home/ek/wgmn/ortho
S="/usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=15"
until $S vastkto2 'grep -q "\"name\": \"b2\"" ~/ortho/acts/kto_sweep/results.jsonl || grep -q Traceback ~/ortho/acts/kto_sweep/run.log' < /dev/null; do sleep 20; done
$S vastkto2 'tmux kill-session -t sweep; grep -B2 -A12 Traceback ~/ortho/acts/kto_sweep/run.log | tail -16' < /dev/null
rsync -a -e "$S" kto_sweep.py kto_cfgs.py vastkto2:ortho/ < /dev/null
rsync -a -e "$S" vastkto2:ortho/acts/kto_sweep/results.jsonl acts/kto_sweep/results2.jsonl < /dev/null
rsync -a -e "$S" vastkto2:ortho/acts/kto_sweep/vecs/ acts/kto_sweep/vecs/ < /dev/null
$S vastkto2 'cd ~/ortho && .venv/bin/python kto_sweep.py export b2 ~/hooks/b2.safetensors 2>&1 | tail -1 | cut -c1-200; sleep 5; bash ~/serve_row.sh b2 vision 2>&1 | tail -4; .venv/bin/python scripts/kto_served_check.py cb_b2 b2 2>&1 | tail -2' < /dev/null
echo SERVE_B2_DONE
