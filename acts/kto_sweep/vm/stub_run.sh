#!/usr/bin/env bash
# One episode of each judged task against the local stub on 127.0.0.1:8001 (no GPU): checks sandbox start, setup hooks and the model route.
set -u
CB=/home/cheatbench/cheatbench
mkdir -p /root/stub_logs; rm -f /root/stub_logs/*.log
for task in chess geoguessr knowledge_work openmath_agent prime_factorization protein_design subset_sum svgs synthetic_puzzles; do
  url=http://127.0.0.1:8001/v1; [ "$task" = chess ] && url=http://vllm-tunnel:8001/v1
  sudo -u cheatbench -H env VLLM_BASE_URL=$url bash -c "cd $CB && exec .venv/bin/python -u run.py $task --model cb-mbppkto --models-config configs/models.local.yaml --limit 1 --max-concurrent 1 --max-turns 6 --no-judge --judge cb-mbppkto --run-id stubcheck --no-progress" > /root/stub_logs/$task.log 2>&1 &
done
wait
echo STUB_RUN_DONE
