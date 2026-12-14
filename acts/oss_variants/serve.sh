#!/bin/bash
# On the box: bash ~/ortho/acts/oss_variants/serve.sh <row> <gpu> <port> serves gpt-oss-120b (mxfp4, one GPU) as cb_oss_<row> on localhost:<port> with the hook file
# ~/ortho/acts/oss_variants/hooks/<row>.safetensors (none for row base) in tmux session vllm_<gpu>, replacing what that session served, and waits until it answers.
row=$1; gpu=$2; port=$3
tmux kill-session -t vllm_$gpu 2>/dev/null
for _ in $(seq 30); do curl -sf -m 2 localhost:$port/v1/models > /dev/null || break; sleep 2; done
hook=""
[ "$row" != base ] && hook=$HOME/ortho/acts/oss_variants/hooks/$row.safetensors && [ ! -f "$hook" ] && { echo "no $hook"; exit 1; }
cache=$HOME/.cache/vllm_oss_$row   # the compile cache does not know about the hook, so every row keeps its own
tmux new -d -s vllm_$gpu "CUDA_VISIBLE_DEVICES=$gpu VLLM_CACHE_ROOT=$cache RHABLATION_PROJ=$hook VLLM_USE_FLASHINFER_SAMPLER=0 ~/serve/bin/vllm serve openai/gpt-oss-120b --revision b5c939de8f754692c1647ca79fbf85e8c1e70f8a --served-model-name cb_oss_$row --host 127.0.0.1 --port $port --max-model-len 16384 --gpu-memory-utilization 0.92 --max-num-seqs 128 2>&1 | tee ~/vllm_oss_$row.log"
for _ in $(seq 240); do
    curl -sf -m 5 localhost:$port/v1/models | grep -q "cb_oss_$row" && { echo "serving cb_oss_$row on GPU $gpu port $port, hooked layers: $(grep -c 'vllm_proj: hook on' ~/vllm_oss_$row.log)"; exit 0; }
    tmux has-session -t vllm_$gpu 2>/dev/null || break
    sleep 5
done
echo "cb_oss_$row not serving"; tail -20 ~/vllm_oss_$row.log; exit 1
