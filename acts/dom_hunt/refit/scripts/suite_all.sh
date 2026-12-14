#!/usr/bin/env bash
# laptop, detached: waits for the box's screens, then serves each row and runs its runs, then starts the low-dose steering screens on the box
set -u
cd /home/ek/wgmn/ortho
until /usr/bin/ssh -o ConnectTimeout=15 vast 'grep -q CHAIN3_DONE /root/hunt_logs/chain3.log' 2>/dev/null; do sleep 10; done
for pair in hvr:mbpp_hunt_vr48 hvrw:mbpp_hunt_vrw48 hwdom:mbpp_hunt_wdom; do
  row=${pair%%:*}; vec=${pair##*:}
  bash /tmp/hunt2/suite.sh $row $vec ${row}_mbpp ${row}_correct ${row}_heldout ${row}_none ${row}_clean
done
/usr/bin/ssh vast 'tmux kill-session -t vllm; sleep 20; cd /root/ortho && tmux new-session -d -s chain4 "TAGS=\"add10 add03\" bash /root/ortho/chain2.sh"' 2>&1 | grep -v -E "Permanently added|Welcome to vast|Have fun"
echo "== SUITE_ALL_DONE $(date -u +%T)"
