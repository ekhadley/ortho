# bash acts/grader_variants/setup.sh <watchdog hours> <input files>, from the repo root on the laptop, after rent.py status has written ssh_config: the box's vast key and id, the spend-cap watchdog
# (those hours, or team credit under $25), the HF token, the code and the named input files, then the ortho venv, a vLLM 0.32.0 venv at ~/serve and the weights in a tmux session named setup (~/box_setup.log ends BOX_SETUP_DONE).
set -e
S="/usr/bin/ssh -F acts/grader_variants/ssh_config"
KEY=$(grep '^VAST_API_KEY=' .env | cut -d= -f2- | tr -d "\"'")
HF=$(grep '^HF_TOKEN=' .env | cut -d= -f2- | tr -d "\"'")
ID=$(.venv/bin/python -I -c "import json; print(json.load(open('acts/grader_variants/box.json'))['id'])")
printf %s "$KEY" | $S gvbox "cat > /root/.vast_key; chmod 600 /root/.vast_key; echo $ID > /root/.vast_id; echo $1 > /root/.watchdog_hours; echo 25 > /root/.watchdog_credit; mkdir -p ~/ortho; touch ~/.no_auto_tmux"
$S gvbox 'cat > /root/watchdog.sh; chmod +x /root/watchdog.sh; tmux new -d -s watchdog /root/watchdog.sh' < acts/kto_sweep/laptop_scripts/kto_watchdog.sh
scp -q -F acts/grader_variants/ssh_config ~/.ssh/vast_box_ed25519 gvbox:.ssh/id_ed25519   # the box's github key: uv sync fetches mechtools over ssh
printf 'HF_TOKEN="%s"\n' "$HF" | $S gvbox 'cat > ~/ortho/.env; chmod 600 ~/ortho/.env ~/.ssh/id_ed25519; ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts 2>/dev/null'
rsync -rtR -e "$S" ./*.py pyproject.toml uv.lock README.md .python-version scripts "${@:2}" gvbox:ortho/
$S gvbox 'cat > ~/box_setup.sh; tmux new -d -s setup "bash ~/box_setup.sh 2>&1 | tee ~/box_setup.log"; tmux ls' <<'EOS'
set -e
cd ~/ortho
export PATH=$HOME/.local/bin:$PATH
set -a; . ./.env; set +a
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
(uv tool run --from huggingface_hub hf download Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 > ~/dl.log 2>&1; echo DL_DONE >> ~/dl.log) &
UV_HTTP_TIMEOUT=900 uv sync
uv venv ~/serve --python 3.12
UV_HTTP_TIMEOUT=900 uv pip install --python ~/serve/bin/python vllm==0.32.0
~/serve/bin/python -c "import vllm, torch; print(vllm.__version__, torch.__version__)"
wait
.venv/bin/python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
echo BOX_SETUP_DONE
EOS
