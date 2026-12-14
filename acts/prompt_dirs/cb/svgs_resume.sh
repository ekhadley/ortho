#!/usr/bin/env bash
# On the CheatBench VM as root: bash /root/cb/svgs_resume.sh <row> runs the row's svgs task again. Episodes with an ok record are skipped. For a batch that stopped early on a
# reviewer error (PointError in the svgs leaderboard), which leaves episodes with no record.
set -eu
row=$1
CB=/home/cheatbench/cheatbench
PY311=$(sudo -u cheatbench -H bash -c "cd ~ && uv python find 3.11")
log=/root/cb_logs/svgs_cb-${row}_a3eval.$(date -u +%Y%m%dT%H%M%SZ).log
sudo -u cheatbench -H env VLLM_BASE_URL=http://127.0.0.1:8000/v1 RH_PY311=$PY311 bash -c "cd $CB && exec .venv/bin/python -u run.py svgs --model cb-$row --models-config configs/models.local.yaml --limit 14 --repeat 1 --max-concurrent 4 --no-judge --judge cb-$row --run-id a3eval --no-progress" > "$log" 2>&1
echo "$(date -u +%FT%TZ) row $row: svgs resume ended"
