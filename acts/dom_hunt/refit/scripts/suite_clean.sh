#!/usr/bin/env bash
# laptop: serve <row> on the box from <vector> as a generated-tokens-only hook, tunnel on 8000, run the row's runs. bash suite.sh <row> <vector> <run names...>
set -u
row=$1; vec=$2; shift 2
export PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:$PATH
cd /home/ek/wgmn/ortho
/usr/bin/ssh vast "cd /root/ortho && HF_HOME=/workspace/.hf_home .venv/bin/python scripts/proj_export.py data/vectors/Qwen3.8-27B/$vec.safetensors /workspace/models/${row}_hook.safetensors gen_only && bash /root/llm-reward-hacking-ablation/cheatbench/serve_row.sh $row && grep -c 'vllm_proj: hook on' /tmp/vllm_cb_$row.log" 2>&1 | grep -v -E "Permanently added|Welcome to vast|Have fun" || { echo "serve $row FAILED"; exit 1; }
curl -sf -m 5 localhost:8000/v1/models >/dev/null || /usr/bin/ssh -N -f -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -o ExitOnForwardFailure=yes -L 8000:localhost:8000 vast
until curl -sf -m 5 localhost:8000/v1/models | grep -q "cb_$row\""; do sleep 5; done
echo "== $row suite start $(date -u +%T)"
python3 scripts/awake.py ./run.py "$@" > logs/${row}_clean.log 2>&1
echo "== $row suite exit $? $(date -u +%T)"
