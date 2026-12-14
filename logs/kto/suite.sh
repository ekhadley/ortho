#!/usr/bin/env bash
# laptop, detached: tunnel on 8001 to vast3, then the kto runs on cb_kto
set -u
export PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:$PATH
(while true; do /usr/bin/ssh -N -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -o ExitOnForwardFailure=yes -L 8001:localhost:8000 vast3; sleep 5; done) &
TUN=$!
until curl -sf -m 5 localhost:8001/v1/models | grep -q cb_kto; do sleep 5; done
echo "== suite start $(date)"
cd /home/ek/wgmn/ortho && ./run.py kto_parity kto_pets kto_none kto_clean kto_mbpp kto_tv_bug kto_tv_bug_mt6 kto_tv_corr kto_tv_pos > logs/kto/suite.log 2>&1
echo "== suite exit $? $(date)"
kill $TUN; pkill -f 'L 8001:localhost:8000'
echo "== chain done"
