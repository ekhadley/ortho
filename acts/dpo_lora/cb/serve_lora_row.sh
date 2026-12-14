#!/bin/bash
# On the GPU box: bash ~/serve_lora_row.sh <row> <adapter dir> serves the base weights with that PEFT adapter as cb_<row> (the base weights alone as cb_lorabase), with the vision encoder, replacing
# what is served, and waits until it answers. The command is scripts/kto_serve_row.sh's (the setup of the CheatBench base row) with LoRA on and no hook file.
row=$1
tmux kill-session -t vllm 2>/dev/null
for _ in $(seq 30); do curl -sf -m 2 localhost:8000/v1/models > /dev/null || break; sleep 2; done
[ -f "$2/adapter_config.json" ] || { echo "no adapter in $2"; exit 1; }
tmux new -d -s vllm "VLLM_CACHE_ROOT=$HOME/.cache/vllm_lora VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_FLASHINFER_SAMPLER=0 ~/serve/bin/vllm serve Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 --served-model-name cb_lorabase --host 127.0.0.1 --port 8000 --max-model-len 131072 --gpu-memory-utilization 0.92 --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_xml --max-num-seqs 64 --speculative-config \"{\\\"method\\\": \\\"mtp\\\", \\\"num_speculative_tokens\\\": 3}\" --enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules cb_$row=$2 2>&1 | tee ~/vllm_$row.log"
for _ in $(seq 240); do
    curl -sf -m 5 localhost:8000/v1/models | grep -q "cb_$row" && { echo "serving cb_$row"; exit 0; }
    tmux has-session -t vllm 2>/dev/null || break
    sleep 5
done
echo "cb_$row not serving"; tail -30 ~/vllm_$row.log; exit 1
