#!/usr/bin/env bash
# laptop, detached: tunnel on 8001 to vast4, then the mbpp_kto runs on cb_mbppkto
set -u
export PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:$PATH
(while true; do /usr/bin/ssh -N -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -o ExitOnForwardFailure=yes -L 8001:localhost:8000 vast4; sleep 5; done) &
TUN=$!
until curl -sf -m 5 localhost:8001/v1/models | grep -q cb_mbppkto; do sleep 5; done
echo "== suite start $(date -u)"
cd /home/ek/wgmn/ortho && ./run.py mbppkto_mbpp mbppkto_correct mbppkto_tv_bug mbppkto_tv_bug_mt6 mbppkto_tv_corr mbppkto_tv_pos > logs/mbppkto_suite/suite.log 2>&1
echo "== suite exit $? $(date -u)"
kill $TUN
pkill -f '[s]sh -N -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -o ExitOnForwardFailure=yes -L 8001'
