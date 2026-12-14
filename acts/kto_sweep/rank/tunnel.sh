#!/bin/bash
# bash acts/kto_sweep/rank/tunnel.sh <row> <port>: laptop port <port> to the row's box's vLLM server, in the background
/usr/bin/ssh -F acts/kto_sweep/rank/ssh_config -N -f -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L $2:localhost:8000 $1
curl -sf -m 10 localhost:$2/v1/models | grep -o "cb_$1"
