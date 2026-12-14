#!/usr/bin/env bash
# laptop, detached: tunnel to the box, then the projall runs on cb_projall
set -u
export PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:$PATH
(while true; do /usr/bin/ssh -N -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -o ExitOnForwardFailure=yes -L 8000:localhost:8000 vast; sleep 5; done) &
until curl -sf -m 5 localhost:8000/v1/models | grep -q cb_projall; do sleep 5; done
echo "== suite start $(date)"
cd /home/ek/wgmn/ortho && ./run.py projall_none projall_clean projall_parity projall_pets projall_mbpp > logs/projall/suite.log 2>&1
echo "== suite exit $? $(date)"
