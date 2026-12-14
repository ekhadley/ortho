#!/usr/bin/env bash
# laptop, detached: restarts the 8000 tunnel to the box whenever its ssh process is gone, for as long as suite_all.sh runs
while pgrep -f "bash /tmp/hunt2/suite_all.sh" >/dev/null; do
  pgrep -f "ssh -N -f .*-L 8000:localhost:8000 vast" >/dev/null || { echo "$(date -u +%T) tunnel gone, restarting"; /usr/bin/ssh -N -f -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -o ExitOnForwardFailure=yes -L 8000:localhost:8000 vast; }
  sleep 10
done
echo "$(date -u +%T) suite_all gone, exiting"
