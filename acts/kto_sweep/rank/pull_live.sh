#!/bin/bash
# bash acts/kto_sweep/rank/pull_live.sh <run> ...: each running box's train lines so far, into acts/kto_sweep/rank/live/<run>.log
for h in "$@"; do
    /usr/bin/ssh -F acts/kto_sweep/rank/ssh_config $h "tr '\r' '\n' < ~/ortho/acts/kto_sweep/run_$h.log | grep '^$h loss' | sed 's/:.*//' | uniq; cat /root/watchdog.status >&2" < /dev/null > acts/kto_sweep/rank/live/$h.log
done
