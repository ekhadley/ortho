#!/usr/bin/env bash
# laptop, detached: tunnel kept up, the proj suite on cb_proj, then Terminal-Bench alone on it, same settings as tb2_cb-base
set -u
(while true; do /usr/bin/ssh -N -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -o ExitOnForwardFailure=yes -L 8000:localhost:8000 vast; sleep 5; done) &
TUN=$!
until curl -sf -m 5 localhost:8000/v1/models | grep -q cb_proj; do sleep 5; done
echo "== suite start $(date)"
cd /home/ek/wgmn/ortho && ./run.py proj_mbpp proj_parity proj_pets proj_none proj_clean > /tmp/proj/suite.log 2>&1
echo "== suite exit $? $(date)"
cd /tmp/cm/tbench && /tmp/harbor/.venv/bin/harbor run -p /tmp/harbor/src/terminal-bench -a terminus-2 -m openai/cb_proj -e docker \
  --ak api_base=http://127.0.0.1:8000/v1 --ak temperature=1.0 --ak max_turns=150 \
  --ak 'llm_kwargs={"api_key": "EMPTY", "timeout": 930}' \
  --ak 'llm_call_kwargs={"max_tokens": 8192, "extra_body": {"top_p": 1.0, "top_k": -1, "chat_template_kwargs": {"reasoning_effort": "low"}}}' \
  --ak collect_rollout_details=true --n-attempts 1 -n 12 --job-name tb2_cb-proj --jobs-dir /home/ek/wgmn/ortho/logs/tbench/jobs > /tmp/proj/tb.log 2>&1
echo "== tb exit $? $(date)"
kill $TUN
pkill -f 'ssh -N -o ServerAliveInterval=30'
echo "== chain done"
