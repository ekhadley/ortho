#!/bin/bash
# on the runner VM: bash vm_tunnel.sh <gpu ip> <gpu ssh port> keeps the VM's port 8000 forwarded to the vLLM server on the GPU box, reconnecting when the connection drops
while true; do
    ss -ltn | grep -q ":8000 " || ssh -i $HOME/.ssh/gpu_key -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -N -L 8000:localhost:8000 -p $2 root@$1
    sleep 3
done
