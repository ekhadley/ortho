#!/bin/bash
# when b2's result is on the second box: export its hook file, restart the worker on the current code with the rest of the sweep queued, and put the hook file on the first box
cd /home/ek/wgmn/ortho
S="/usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=15"
until $S vastkto2 'grep -q "\"name\": \"b2\"" ~/ortho/acts/kto_sweep/results.jsonl || grep -q Traceback ~/ortho/acts/kto_sweep/run.log' < /dev/null; do sleep 20; done
$S vastkto2 'tmux kill-session -t sweep; grep -B2 -A12 Traceback ~/ortho/acts/kto_sweep/run.log | tail -16' < /dev/null
rsync -a -e "$S" kto_sweep.py kto_cfgs.py vastkto2:ortho/ < /dev/null
$S vastkto2 'cd ~/ortho && .venv/bin/python kto_sweep.py export b2 ~/hooks/b2.safetensors 2>&1 | tail -1 | cut -c1-200; printf "t_b2\ng_shift\ng_shift_b03\nt_goffset\ng_cot\ng_answer\ng_perlayer\ng_rank2\ng_clamp\ng_nboth\ng_pertoken\ng_beta03\ng_shift_kl1\ng_beta003\ng_honest_kl\ng_reflect\ng_half\ng_l40_63\ng_l36\ng_l44\ng_l0_63\ng_rank4\n" > acts/kto_sweep/queue.txt; tmux new -d -s sweep "bash ~/sweep.sh"; tmux ls | cut -c1-40' < /dev/null
rsync -a -e "$S" vastkto2:hooks/b2.safetensors /tmp/b2_hook.safetensors < /dev/null && rsync -a -e "$S" /tmp/b2_hook.safetensors vastkto:hooks/b2.safetensors < /dev/null
$S vastkto 'ls -la ~/hooks' < /dev/null
rsync -a -e "$S" vastkto2:ortho/acts/kto_sweep/results.jsonl acts/kto_sweep/results2.jsonl < /dev/null
echo AFTER_B2_DONE
