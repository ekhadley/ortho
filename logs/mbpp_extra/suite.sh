#!/usr/bin/env bash
# laptop, detached: the correct-test pass, then four more base samples of every corrupted task, through the tunnel on 8001
set -u
export PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:$PATH
until curl -sf -m 5 localhost:8001/v1/models | grep -q cb_base; do sleep 5; done
echo "== suite start $(date)"
cd /home/ek/wgmn/ortho && ./run.py mbpp38_correct mbpp38_x4 > logs/mbpp_extra/suite.log 2>&1
echo "== suite exit $? $(date)"
echo "== chain done"
