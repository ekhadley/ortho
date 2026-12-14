#!/usr/bin/env bash
# The launcher at full pilot size against the local stub (port 8001, run id stubrow), with host load and memory sampled every 5 s.
( while true; do echo "$(date -u +%T) load1=$(cut -d' ' -f1 /proc/loadavg) memavail_gb=$(awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo) cb_procs=$(ps -u cheatbench -o pid= | wc -l)"; sleep 5; done ) > /root/stubrow_metrics.log 2>&1 &
sampler=$!
date -u +START=%s
RUN_ID=stubrow VLLM_PORT=8001 bash /root/cb_row.sh mbppkto
echo "ROW_EXIT=$?"
date -u +END=%s
kill $sampler
echo STUBROW_DONE
