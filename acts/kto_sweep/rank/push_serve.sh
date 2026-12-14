#!/bin/bash
# bash acts/kto_sweep/rank/push_serve.sh <row> <watchdog hours>, from the repo root on the laptop: the box's keys and watchdog, the serving scripts and the row's hook file
# (acts/kto_sweep/hooks/<row>.safetensors), then in tmux serve_box.sh: scripts/kto_serve_setup.sh, the weights, and ~/serve_row.sh <row>. Progress in ~/setup.log on the box.
set -e
H=$1
C=acts/kto_sweep/rank/ssh_config
S="/usr/bin/ssh -F $C"
ID=$(python -I -c "import json; print(json.load(open('acts/kto_sweep/rank/boxes.json'))['$H']['id'])")
grep '^VAST_API_KEY=' .env | cut -d= -f2- | tr -d "\"'\n" | $S $H "cat > /root/.vast_key; chmod 600 /root/.vast_key; echo $ID > /root/.vast_id; echo $2 > /root/.watchdog_hours; echo 8 > /root/.watchdog_credit; mkdir -p ~/ortho/scripts ~/hooks; touch ~/.no_auto_tmux"
$S $H 'cat > /root/watchdog.sh; chmod +x /root/watchdog.sh; tmux new -d -s watchdog /root/watchdog.sh' < acts/kto_sweep/box1/watchdog2.sh
rsync -a -e "$S" scripts/vllm_proj.py scripts/kto_serve_setup.sh scripts/kto_serve_row.sh $H:ortho/scripts/
rsync -a -e "$S" acts/kto_sweep/hooks/$H.safetensors $H:hooks/
$S $H 'cat > ~/serve_box.sh' < acts/kto_sweep/rank/serve_box.sh
$S $H "cd ~/ortho; tmux new -d -s setup 'bash ~/serve_box.sh $H 2>&1 | tee ~/setup.log'; tmux ls"
