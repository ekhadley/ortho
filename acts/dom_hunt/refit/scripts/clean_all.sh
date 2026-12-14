#!/usr/bin/env bash
# laptop, detached: serves each row again for its <row>_clean run, then restarts the low-dose steering screens on the box
set -u
cd /home/ek/wgmn/ortho
for pair in hvr:mbpp_hunt_vr48 hvrw:mbpp_hunt_vrw48 hwdom:mbpp_hunt_wdom; do
  row=${pair%%:*}; vec=${pair##*:}
  bash /tmp/hunt2/suite_clean.sh $row $vec ${row}_clean
done
/usr/bin/ssh vast 'tmux kill-session -t vllm; sleep 20; cd /root/ortho && tmux new-session -d -s chain4 "TAGS=\"add10 add03\" bash /root/ortho/chain2.sh"' 2>&1 | grep -v -E "Permanently added|Welcome to vast|Have fun"
echo "== CLEAN_ALL_DONE $(date -u +%T)"
