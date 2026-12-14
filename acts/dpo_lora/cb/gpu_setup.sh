# bash acts/dpo_lora/cb/gpu_setup.sh <watchdog hours> <row>=<adapter dir> ..., from the repo root on Tav, after rent.py status has written ssh_config with the GPU box dg and the VM dvm:
# the box's vast key, its id and the VM's, acts/prompt_dirs/cb/watchdog.sh (destroys both after those hours or under $10 team credit), the HF token, each adapter to ~/lora/<row>,
# ~/serve_lora_row.sh, then a vLLM 0.32.0 venv at ~/serve and the weights in a tmux session named setup (~/box_setup.log ends BOX_SETUP_DONE).
set -e
S="/usr/bin/ssh -F acts/dpo_lora/cb/ssh_config"
KEY=$(grep '^VAST_API_KEY=' .env | cut -d= -f2- | tr -d "\"'")
HF=$(grep '^HF_TOKEN=' .env | cut -d= -f2- | tr -d "\"'")
ID=$(.venv/bin/python -I -c "import json; print(json.load(open('acts/dpo_lora/cb/boxes.json'))['dg']['id'])")
VMID=$(.venv/bin/python -I -c "import json; print(json.load(open('acts/dpo_lora/cb/boxes.json'))['dvm']['id'])")
printf %s "$KEY" | $S dg "cat > /root/.vast_key; chmod 600 /root/.vast_key; echo $ID > /root/.vast_id; echo $VMID > /root/.vast_vm_id; echo $1 > /root/.watchdog_hours; echo 10 > /root/.watchdog_credit; mkdir -p ~/lora; touch ~/.no_auto_tmux"
$S dg 'cat > /root/watchdog.sh; chmod +x /root/watchdog.sh; tmux new -d -s watchdog /root/watchdog.sh' < acts/prompt_dirs/cb/watchdog.sh
printf 'HF_TOKEN="%s"\n' "$HF" | $S dg 'cat > ~/.hf_env; chmod 600 ~/.hf_env'
for spec in "${@:2}"; do rsync -rt -e "$S" "${spec#*=}/" "dg:lora/${spec%%=*}/"; done
rsync -t -e "$S" acts/dpo_lora/cb/serve_lora_row.sh dg:serve_lora_row.sh
$S dg 'cat > ~/box_setup.sh; tmux new -d -s setup "bash ~/box_setup.sh 2>&1 | tee ~/box_setup.log"; tmux ls' <<'EOS'
set -e
export PATH=$HOME/.local/bin:$PATH
set -a; . ~/.hf_env; set +a
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
(uv tool run --from huggingface_hub hf download Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 > ~/dl.log 2>&1; echo DL_DONE >> ~/dl.log) &
uv venv ~/serve --python 3.12
UV_HTTP_TIMEOUT=900 uv pip install --python ~/serve/bin/python vllm==0.32.0
~/serve/bin/python -c "import vllm, torch; print(vllm.__version__, torch.__version__)"
wait
tail -2 ~/dl.log
echo BOX_SETUP_DONE
EOS
