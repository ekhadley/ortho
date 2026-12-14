#!/bin/bash
# keeps the laptop's port 8000 forwarded to the vLLM server on box vastblanks: starts a tunnel whenever nothing listens on 8000, so a dropped connection (network change, VPN) is replaced within seconds
while true; do
    ss -ltn | grep -q ":8000 " || /usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -N -L 8000:localhost:8000 vastblanks
    sleep 3
done
