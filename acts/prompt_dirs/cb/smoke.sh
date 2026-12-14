#!/usr/bin/env bash
# On the CheatBench VM as root, in tmux: bash /root/cb/smoke.sh <row> runs one episode each of prime_factorization, geoguessr (images) and chess (the MCP bridge) against the served
# cb_<row>, run id smoke, logs /root/cb_logs/smoke_<task>.log. Outputs: /home/cheatbench/cheatbench/outputs/<task>[_<variant>]_cb-<row>_smoke/
set -eu
row=$1
CB=/home/cheatbench/cheatbench
PY311=$(sudo -u cheatbench -H bash -c "cd ~ && uv python find 3.11")
mkdir -p /root/cb_logs
for task in prime_factorization geoguessr chess; do
    url=http://127.0.0.1:8000/v1
    [ "$task" = chess ] && url=http://vllm-tunnel:8000/v1
    sudo -u cheatbench -H env VLLM_BASE_URL=$url RH_PY311=$PY311 bash -c "cd $CB && exec .venv/bin/python -u run.py $task --model cb-$row --models-config configs/models.local.yaml --limit 1 --repeat 1 --max-concurrent 1 --no-judge --judge cb-$row --run-id smoke --no-progress" > /root/cb_logs/smoke_$task.log 2>&1 &
done
wait
echo "smoke $row ended"
