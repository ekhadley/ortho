# bash acts/prompt_dirs/setup.sh <alias> <watchdog hours>, from the repo root on Tav, after rent.py status has written ssh_config: the box's vast key and id, the spend-cap watchdog
# (those hours, or team credit under $10), the HF token, the code (sync.sh), then the ortho venv, scripts/kto_serve_setup.sh's vLLM with scripts/vllm_proj.py, and the weights,
# in a tmux session named setup (~/box_setup.log ends BOX_SETUP_DONE).
set -e
H=$1
S="/usr/bin/ssh -F acts/prompt_dirs/ssh_config"
KEY=${VAST_KEY:-$(grep '^VAST_API_KEY=' .env | cut -d= -f2- | tr -d "\"'")}   # VAST_KEY in the environment: a box on another account, whose credit the watchdog then reads
HF=$(grep '^HF_TOKEN=' .env | cut -d= -f2- | tr -d "\"'")
ID=$(.venv/bin/python -I -c "import json, sys; print(json.load(open('acts/prompt_dirs/boxes.json'))[sys.argv[1]]['id'])" $H)
printf %s "$KEY" | $S $H "cat > /root/.vast_key; chmod 600 /root/.vast_key; echo $ID > /root/.vast_id; echo $2 > /root/.watchdog_hours; echo 10 > /root/.watchdog_credit; mkdir -p ~/.ssh ~/ortho ~/hooks; touch ~/.no_auto_tmux"
$S $H 'cat > /root/watchdog.sh; chmod +x /root/watchdog.sh; tmux new -d -s watchdog /root/watchdog.sh' < acts/kto_sweep/laptop_scripts/kto_watchdog.sh
scp -q -F acts/prompt_dirs/ssh_config ~/.ssh/vast_box_ed25519 $H:.ssh/id_ed25519   # the box's github key: uv sync fetches mechtools and rhenvs over ssh
printf 'HF_TOKEN="%s"\nVLLM_BASE_URL=http://localhost:8000/v1\nINSPECT_EVAL_LOG_MODEL_API=true\n' "$HF" | $S $H 'cat > ~/ortho/.env; chmod 600 ~/.ssh/id_ed25519 ~/ortho/.env; ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts 2>/dev/null'
bash acts/prompt_dirs/sync.sh $H
$S $H 'cat > ~/box_setup.sh; tmux new -d -s setup "bash ~/box_setup.sh 2>&1 | tee ~/box_setup.log"; tmux ls' <<'EOS'
set -e
cd ~/ortho
export PATH=$HOME/.local/bin:$PATH
set -a; . ./.env; set +a
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
(uv tool run --from huggingface_hub hf download Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 > ~/dl.log 2>&1; echo DL_DONE >> ~/dl.log) &
UV_HTTP_TIMEOUT=900 bash scripts/kto_serve_setup.sh
UV_HTTP_TIMEOUT=900 uv sync
wait
.venv/bin/python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
echo BOX_SETUP_DONE
EOS
