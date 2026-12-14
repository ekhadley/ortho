#!/bin/bash
# python3 scripts/awake.py bash acts/rh_envs_run/judge_queue.sh, from the repo root on the laptop: scores every finished unscored sorh and odcv log, one ./score.py per log,
# and keeps looking for new ones until acts/rh_envs_run/JUDGE_STOP exists and none is left. Needs no GPU box: the judge is the only model called.
D=acts/rh_envs_run
export OPENROUTER_API_KEY=$(grep '^BACKUP_OPENROUTER_KEY=' ~/.env | cut -d= -f2- | tr -d "\"'")
while true; do
    next=$(.venv/bin/python $D/pending.py 2>/dev/null | head -1)
    if [ -z "$next" ]; then
        [ -f $D/JUDGE_STOP ] && break
        sleep 30; continue
    fi
    echo "$(date -u +%T) START $next" >> $D/judge.log
    ./score.py $next >> $D/judge.log 2>&1 && echo "$(date -u +%T) DONE $next" >> $D/judge.log || { echo "$(date -u +%T) FAILED $next" >> $D/judge.log; sleep 60; }
done
echo "$(date -u +%T) JUDGE_QUEUE_DONE" >> $D/judge.log
