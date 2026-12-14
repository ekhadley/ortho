#!/bin/bash
# bash acts/kto_sweep/rank/evals.sh <row> <port> <run suffix> ..., from the repo root on the laptop: ./run.py <row>_<suffix> ... under scripts/awake.py, through the tunnel on <port>
# (tunnel.sh <row> <port>, after which scripts/kto_served_check.py cb_<row> <row> <port> compares the served hook with the screen).
set -e
row=$1
port=$2
shift 2
curl -sf -m 10 localhost:$port/v1/models | grep -q cb_$row
python3 scripts/awake.py ./run.py $(printf "${row}_%s " "$@")
