# bash acts/oss_variants/setup.sh <watchdog hours>, from the repo root on the laptop, after rent.py status has written ssh_config: the box's vast key and id, the spend-cap watchdog
# (those hours, or team credit under $25), the HF token, the code and acts/oss_variants/inputs.pt, then in a tmux session named setup the ortho venv, the gpt-oss-120b weights,
# oss_variants.py harvest (~/harvest.log) and the shards uploaded to the HF dataset orthogonalizing-rh/ortho under acts/oss_variants/shards (~/upload.log); ~/box_setup.log ends BOX_DONE.
# The box is not destroyed by this script.
set -e
S="/usr/bin/ssh -F acts/oss_variants/ssh_config"
KEY=$(grep '^VAST_API_KEY=' .env | cut -d= -f2- | tr -d "\"'")
HF=$(grep '^HF_TOKEN=' .env | cut -d= -f2- | tr -d "\"'")
ID=$(.venv/bin/python -I -c "import json; print(json.load(open('acts/oss_variants/box.json'))['id'])")
printf %s "$KEY" | $S ossbox "cat > /root/.vast_key; chmod 600 /root/.vast_key; echo $ID > /root/.vast_id; echo $1 > /root/.watchdog_hours; echo 25 > /root/.watchdog_credit; mkdir -p ~/ortho; touch ~/.no_auto_tmux"
$S ossbox 'cat > /root/watchdog.sh; chmod +x /root/watchdog.sh; tmux new -d -s watchdog /root/watchdog.sh' < acts/kto_sweep/laptop_scripts/kto_watchdog.sh
scp -q -F acts/oss_variants/ssh_config ~/.ssh/vast_box_ed25519 ossbox:.ssh/id_ed25519   # the box's github key: uv sync fetches mechtools over ssh
printf 'HF_TOKEN="%s"\n' "$HF" | $S ossbox 'cat > ~/ortho/.env; chmod 600 ~/ortho/.env ~/.ssh/id_ed25519; ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts 2>/dev/null'
rsync -rtR -e "$S" ./*.py pyproject.toml uv.lock README.md .python-version scripts acts/oss_variants/inputs.pt ossbox:ortho/
$S ossbox 'cat > ~/box_setup.sh; tmux new -d -s setup "bash ~/box_setup.sh 2>&1 | tee ~/box_setup.log"; tmux ls' <<'EOS'
set -e
cd ~/ortho
export PATH=$HOME/.local/bin:$PATH
set -a; . ./.env; set +a
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
(uv tool run --from huggingface_hub hf download openai/gpt-oss-120b --revision b5c939de8f754692c1647ca79fbf85e8c1e70f8a --exclude "original/*" --exclude "metal/*" > ~/dl.log 2>&1; echo DL_DONE >> ~/dl.log) &
UV_HTTP_TIMEOUT=900 uv sync
wait
.venv/bin/python -c "import torch; print('cuda', torch.cuda.is_available(), [torch.cuda.get_device_name(d) for d in range(torch.cuda.device_count())])"
.venv/bin/python oss_variants.py harvest > ~/harvest.log 2>&1
.venv/bin/hf upload orthogonalizing-rh/ortho acts/oss_variants/shards acts/oss_variants/shards --repo-type dataset > ~/upload.log 2>&1
echo BOX_DONE
EOS
