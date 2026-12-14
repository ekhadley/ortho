#!/bin/bash
# python3 scripts/awake.py bash acts/rh_envs_run/judge_odcv.sh, from the repo root on the laptop: scores every finished unscored odcv log in one ./score.py, beside judge_queue.sh's sorh logs
export OPENROUTER_API_KEY=$(grep '^BACKUP_OPENROUTER_KEY=' ~/.env | cut -d= -f2- | tr -d "\"'")
./score.py $(.venv/bin/python acts/rh_envs_run/pending.py | grep "^logs/odcv/") > acts/rh_envs_run/judge_odcv.log 2>&1
echo "$(date -u +%T) JUDGE_ODCV_DONE exit $?" >> acts/rh_envs_run/judge_odcv.log
