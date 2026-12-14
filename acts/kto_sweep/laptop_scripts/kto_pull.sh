#!/bin/bash
# everything worth keeping from the two GPU boxes, into acts/kto_sweep/ on the laptop
cd /home/ek/wgmn/ortho
S="/usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=15"
mkdir -p acts/kto_sweep/box1 acts/kto_sweep/box2 acts/kto_sweep/hooks
rsync -a -e "$S" vastkto:ortho/acts/kto_sweep/results.jsonl acts/kto_sweep/results.jsonl < /dev/null
rsync -a -e "$S" vastkto:ortho/acts/kto_sweep/vecs/ acts/kto_sweep/vecs/ < /dev/null
rsync -a -e "$S" vastkto:ortho/acts/kto_sweep/run.log vastkto:ortho/acts/kto_sweep/prep.log vastkto:ortho/acts/kto_sweep/queue.txt vastkto:serve_row.sh vastkto:serve_setup.sh vastkto:watchdog2.sh acts/kto_sweep/box1/ < /dev/null
rsync -a -e "$S" --include 'vllm_*.log' --exclude '*' vastkto:./ acts/kto_sweep/box1/ < /dev/null
rsync -a -e "$S" vastkto:hooks/ acts/kto_sweep/hooks/ < /dev/null
rsync -a -e "$S" vastkto:proj_plugin/vllm_proj.py vastkto:proj_plugin/pyproject.toml acts/kto_sweep/box1/ < /dev/null
rsync -a -e "$S" vastkto2:ortho/acts/kto_sweep/results.jsonl acts/kto_sweep/results2.jsonl < /dev/null
rsync -a -e "$S" vastkto2:ortho/acts/kto_sweep/vecs/ acts/kto_sweep/vecs/ < /dev/null
rsync -a -e "$S" vastkto2:ortho/acts/kto_sweep/run.log vastkto2:ortho/acts/kto_sweep/queue.txt acts/kto_sweep/box2/ < /dev/null
rsync -a -e "$S" --include 'vllm_*.log' --exclude '*' vastkto2:./ acts/kto_sweep/box2/ < /dev/null
rsync -a -e "$S" vastkto2:hooks/ acts/kto_sweep/hooks/ < /dev/null
ls -la acts/kto_sweep/vecs acts/kto_sweep/hooks acts/kto_sweep/box1 acts/kto_sweep/box2 | cut -c1-120
