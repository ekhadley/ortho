#!/usr/bin/env bash
# laptop, detached: keeps a tunnel on 8001 to vast3 until killed
while true; do /usr/bin/ssh -N -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -o ExitOnForwardFailure=yes -L 8001:localhost:8000 vast3; sleep 5; done
