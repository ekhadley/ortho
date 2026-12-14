# Tav, from the repo root: after the pdout_s36zeroall runs, serve pdout_s36capall on pdz (new vllm_proj.py with cap), check it against HF, then its MBPP runs through the tunnel on 8009
set -e
S="/usr/bin/ssh -F acts/prompt_dirs/ssh_config"
job wait ortho-s36zeroall
bash acts/prompt_dirs/sync.sh pdz
$S pdz 'cp ~/ortho/scripts/vllm_proj.py ~/proj_plugin/vllm_proj.py; tmux kill-session -t vllm 2>/dev/null; for _ in $(seq 60); do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk "{exit !(\$1 < 2000)}" && break; sleep 5; done
cd ~/ortho && rm -rf ~/hk2 && mkdir ~/hk2 && cp ~/hooks/pdout_s36capall.safetensors ~/hk2/ && .venv/bin/python scripts/pdom_check.py hf ~/hk2 ~/hf_check_cap.json 2>&1 | tail -3
bash ~/serve_row.sh pdout_s36capall > ~/serve_pdout_s36capall.log 2>&1; tail -2 ~/serve_pdout_s36capall.log; grep -m1 "vllm_proj: hook on" ~/vllm_pdout_s36capall.log
.venv/bin/python scripts/pdom_check.py served pdout_s36capall ~/hf_check_cap.json 2>&1 | tail -1'
curl -sf localhost:8009/v1/models | grep -q cb_pdout_s36capall
.venv/bin/python run.py pdout_s36capall_mbpp pdout_s36capall_correct
