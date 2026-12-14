#!/bin/bash
# box 1 takes over b1 for the laptop suite: raise both boxes' time caps, copy b1's hook file and result line over, serve it there without the vision encoder, check it against the screen
cd /home/ek/wgmn/ortho
S="/usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=15"
$S vastkto2 'echo 9 > /root/.watchdog_hours; sha256sum ~/hooks/b1.safetensors' < /dev/null
$S vastkto 'echo 9 > /root/.watchdog_hours' < /dev/null
mkdir -p acts/kto_sweep/hooks
scp -q -o LogLevel=ERROR vastkto2:hooks/b1.safetensors acts/kto_sweep/hooks/b1.safetensors < /dev/null
scp -q -o LogLevel=ERROR acts/kto_sweep/hooks/b1.safetensors vastkto:hooks/b1.safetensors < /dev/null
scp -q -o LogLevel=ERROR acts/kto_sweep/results2.jsonl vastkto:ortho/acts/kto_sweep/results2.jsonl < /dev/null
scp -q -o LogLevel=ERROR scripts/kto_served_check.py vastkto:ortho/scripts/kto_served_check.py < /dev/null
$S vastkto 'sha256sum ~/hooks/b1.safetensors; cd ~/ortho && sed "s/results.jsonl/results2.jsonl/" scripts/kto_served_check.py > scripts/kto_served_check2.py; bash ~/serve_row.sh b1 2>&1 | tail -3; .venv/bin/python scripts/kto_served_check2.py cb_b1 b1 2>&1 | tail -2' < /dev/null
echo B1_BOX1_DONE
