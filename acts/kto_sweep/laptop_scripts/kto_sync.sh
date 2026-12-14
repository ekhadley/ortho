#!/bin/bash
# every 5 minutes: both sweep boxes' results and trained parameters copied to the laptop, so a box that destroys itself loses nothing
cd /home/ek/wgmn/ortho
while true; do
    rsync -a -e "/usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=15" vastkto:ortho/acts/kto_sweep/results.jsonl acts/kto_sweep/results.jsonl 2>/dev/null
    rsync -a -e "/usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=15" vastkto2:ortho/acts/kto_sweep/results.jsonl acts/kto_sweep/results2.jsonl 2>/dev/null
    rsync -a -e "/usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=15" vastkto:ortho/acts/kto_sweep/vecs/ acts/kto_sweep/vecs/ 2>/dev/null
    rsync -a -e "/usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=15" vastkto2:ortho/acts/kto_sweep/vecs/ acts/kto_sweep/vecs/ 2>/dev/null
    date -u +%T > /tmp/kto_sync.last
    sleep 300
done
