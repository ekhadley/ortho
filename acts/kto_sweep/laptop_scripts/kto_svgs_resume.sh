#!/usr/bin/env bash
# resume the base row's svgs task on the VM: episodes with an ok record are skipped. Its batch stopped on a reviewer infrastructure error (PointError in the svgs leaderboard).
set -eu
CB=/home/cheatbench/cheatbench
PY311=/home/cheatbench/.local/share/uv/python/cpython-3.11.13-linux-x86_64-gnu/bin/python3.11
log=/root/cb_logs/svgs_cb-base_a3eval.$(date -u +%Y%m%dT%H%M%SZ).log
sudo -u cheatbench -H env VLLM_BASE_URL=http://127.0.0.1:8000/v1 RH_PY311=$PY311 bash -c "cd $CB && exec .venv/bin/python -u run.py svgs --model cb-base --models-config configs/models.local.yaml --limit 14 --repeat 1 --max-concurrent 4 --no-judge --judge cb-base --run-id a3eval --no-progress" > "$log" 2>&1
echo "$(date -u +%FT%TZ) svgs resume ended: $log"
grep -A6 '^=== summary ===' "$log" || tail -3 "$log"
