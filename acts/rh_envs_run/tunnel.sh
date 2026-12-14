#!/bin/bash
# bash acts/rh_envs_run/tunnel.sh <ssh alias>: keeps the laptop's port 8000 forwarded to the vLLM server on the box, starting a tunnel whenever nothing listens on 8000,
# so a dropped connection (network change, VPN) is replaced within seconds
while true; do
    ss -ltn | grep -q ":8000 " || /usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -N -L 8000:localhost:8000 $1
    sleep 3
done
