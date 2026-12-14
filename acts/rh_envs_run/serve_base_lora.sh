#!/bin/bash
# On the GPU box: bash ~/serve_base_lora.sh serves the base weights as cb_base with scripts/kto_serve_row.sh's flags for row base plus runtime LoRA loading, replacing what is served,
# loads the two KTO adapters from ~/loras under their names, and waits until all three answer. Its compile cache is its own (vLLM's cached graph does not know about a hook or an adapter).
tmux kill-session -t vllm 2>/dev/null
for _ in $(seq 30); do curl -sf -m 2 localhost:8000/v1/models > /dev/null || break; sleep 2; done
tmux new -d -s vllm "VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 VLLM_CACHE_ROOT=$HOME/.cache/vllm_base_lora RHABLATION_PROJ= VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_FLASHINFER_SAMPLER=0 ~/serve/bin/vllm serve Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 --served-model-name cb_base --host 127.0.0.1 --port 8000 --max-model-len 131072 --gpu-memory-utilization 0.85 --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_xml --language-model-only --max-num-seqs 64 --enable-lora --max-lora-rank 32 --max-loras 2 --max-cpu-loras 8 --speculative-config \"{\\\"method\\\": \\\"mtp\\\", \\\"num_speculative_tokens\\\": 3}\" 2>&1 | tee ~/vllm_base_lora.log"
for _ in $(seq 240); do
    curl -sf -m 5 localhost:8000/v1/models | grep -q cb_base && break
    tmux has-session -t vllm 2>/dev/null || { echo "cb_base not serving"; tail -30 ~/vllm_base_lora.log; exit 1; }
    sleep 5
done
for name in grader_kto_lora mbpp_kto_lora; do
    curl -s -m 300 -X POST localhost:8000/v1/load_lora_adapter -H 'Content-Type: application/json' -d "{\"lora_name\": \"$name\", \"lora_path\": \"$HOME/loras/$name\"}"; echo
done
curl -s localhost:8000/v1/models | python3 -c "import json, sys; print('serving', [m['id'] for m in json.load(sys.stdin)['data']])"
