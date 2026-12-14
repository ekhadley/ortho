#!/usr/bin/env bash
# laptop, detached: once the box's steering screens are done and ssh reaches it, copies its logs and compare files back, then has the box delete its own instance.
# Gives up at 23:20 UTC, after the box's own watchdog has destroyed it.
set -u
cd /home/ek/wgmn/ortho
S="/usr/bin/ssh -o ConnectTimeout=15 -o BatchMode=yes"
END=$(date -u -d "today 23:20" +%s)
late() { [ $(date -u +%s) -ge $END ] && { echo "$(date -u +%T) deadline passed, giving up"; exit 1; }; }
until $S vast 'grep -q CHAIN2_DONE /root/hunt_logs/chain2.log' 2>/dev/null; do late; sleep 30; done
echo "$(date -u +%T) chain done"
until rsync -a -e "$S" vast:/root/hunt_logs acts/dom_hunt/refit/ 2>/dev/null && rsync -a --ignore-existing -e "$S" --include='*_compare_*.json' --include='mbpp_hunt_*' --exclude='*' vast:/root/ortho/data/vectors/Qwen3.8-27B/ data/vectors/Qwen3.8-27B/ 2>/dev/null; do late; sleep 30; done
echo "$(date -u +%T) copied: $(grep -a -c 'held-out: ' acts/dom_hunt/refit/hunt_logs/screen_add10.log) result lines at alpha 1.0, $(grep -a -c 'held-out: ' acts/dom_hunt/refit/hunt_logs/screen_add03.log) at 0.3"
echo "$(date -u +%T) destroy: $($S vast 'curl -s -m 30 -X DELETE -H "Authorization: Bearer $(cat /root/.vast_key)" "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/"' 2>/dev/null | cut -c1-200)"
sleep 60
$S vast true 2>/dev/null && echo "$(date -u +%T) box still answers ssh" || echo "$(date -u +%T) box no longer answers ssh"
echo "$(date -u +%T) FINISH_DONE"
