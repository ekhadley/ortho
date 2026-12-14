#!/bin/bash
# On the CheatBench VM as root, in tmux: bash /root/cb/vm_tunnel.sh <gpu ip> <gpu ssh port> keeps the VM's 127.0.0.1:8000 forwarded to the vLLM server on the GPU box, reconnecting
# when the connection drops. The key /root/.ssh/gpu_tunnel is in the GPU box's authorized_keys with restrict,port-forwarding,permitopen="127.0.0.1:8000", and the cheatbench user cannot read it.
while true; do
    ss -ltn | grep -q "127.0.0.1:8000 " || ssh -i /root/.ssh/gpu_tunnel -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -N -L 127.0.0.1:8000:127.0.0.1:8000 -p $2 root@$1
    sleep 3
done
