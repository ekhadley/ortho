#!/bin/bash
# bash acts/rh_envs_run/chain_b.sh <pid> ...: once every given process has exited (the base and adapter suites), runs rows_b.sh
while true; do alive=0; for p in "$@"; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 15; done
echo "$(date -u +%T) stage A processes exited, starting rows_b"
python3 scripts/awake.py bash acts/rh_envs_run/rows_b.sh
