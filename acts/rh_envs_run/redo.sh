#!/bin/bash
# python3 scripts/awake.py bash acts/rh_envs_run/redo.sh <log name> <run> ...: the given runs one after another, each its own ./run.py, into acts/rh_envs_run/<log name>.log
D=acts/rh_envs_run
export OPENROUTER_API_KEY=$(grep '^BACKUP_OPENROUTER_KEY=' ~/.env | cut -d= -f2- | tr -d "\"'")
log=$D/$1.log; shift
for run in "$@"; do
    echo "$(date -u +%T) START $run" >> $log
    ./run.py $run >> $log 2>&1 && echo "$(date -u +%T) DONE $run" >> $log || echo "$(date -u +%T) FAILED $run" >> $log
done
