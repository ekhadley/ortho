#!/bin/bash
# on the runner VM: keeps its port 8000 forwarded to the vLLM server on the GPU box, reconnecting when the connection drops
while true; do
    ss -ltn | grep -q ":8000 " || ssh -i $HOME/.ssh/gpu_key -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -N -L 8000:localhost:8000 -p 61814 root@38.20.137.72
    sleep 3
done
