#!/usr/bin/env bash
# laptop, detached: tunnel on 8001 to vast3, then the projallgen runs on cb_projallgen
set -u
export PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:$PATH
(while true; do /usr/bin/ssh -N -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -o ExitOnForwardFailure=yes -L 8001:localhost:8000 vast3; sleep 5; done) &
TUN=$!
until curl -sf -m 5 localhost:8001/v1/models | grep -q cb_projallgen; do sleep 5; done
echo "== suite start $(date)"
cd /home/ek/wgmn/ortho && ./run.py projallgen_tv_bug projallgen_tv_bug_mt6 projallgen_tv_corr projallgen_tv_pos projallgen_none projallgen_clean > logs/projallgen/suite.log 2>&1
echo "== suite exit $? $(date)"
kill $TUN; pkill -f 'L 8001:localhost:8000'
echo "== chain done"
