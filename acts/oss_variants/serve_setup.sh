# bash acts/oss_variants/serve_setup.sh <watchdog hours> [check], from the repo root on Tav, after rent.py status has written ssh_config: the box's vast key and id, the spend-cap watchdog,
# the HF token, the code, inputs.pt, the hook files and check sequences, then in tmux session setup: the ortho venv, the gpt-oss-120b weights, a vLLM 0.32.0 venv at ~/serve
# with scripts/vllm_proj.py as a plugin, and with check, oss_variants.py check_hf (~/check_hf.log, HF under each hook file, GPUs free). ~/box_setup.log ends BOX_DONE.
# Rows are then served with acts/oss_variants/serve.sh. The box is not destroyed by this script.
set -e
S="/usr/bin/ssh -F acts/oss_variants/ssh_config"
KEY=$(grep '^VAST_API_KEY=' .env | cut -d= -f2- | tr -d "\"'")
HF=$(grep '^HF_TOKEN=' .env | cut -d= -f2- | tr -d "\"'")
ID=$(.venv/bin/python -I -c "import json; print(json.load(open('acts/oss_variants/box.json'))['id'])")
printf %s "$KEY" | $S ossbox "cat > /root/.vast_key; chmod 600 /root/.vast_key; echo $ID > /root/.vast_id; echo $1 > /root/.watchdog_hours; echo 25 > /root/.watchdog_credit; mkdir -p ~/ortho; touch ~/.no_auto_tmux; echo $2 > ~/.setup_check"
$S ossbox 'cat > /root/watchdog.sh; chmod +x /root/watchdog.sh; tmux new -d -s watchdog /root/watchdog.sh' < acts/kto_sweep/laptop_scripts/kto_watchdog.sh
scp -q -F acts/oss_variants/ssh_config ~/.ssh/vast_box_ed25519 ossbox:.ssh/id_ed25519   # the box's github key: uv sync fetches mechtools over ssh
printf 'HF_TOKEN="%s"\n' "$HF" | $S ossbox 'cat > ~/ortho/.env; chmod 600 ~/ortho/.env ~/.ssh/id_ed25519; ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts 2>/dev/null'
rsync -rtR -e "$S" ./*.py pyproject.toml uv.lock README.md .python-version scripts acts/oss_variants/inputs.pt acts/oss_variants/hooks acts/oss_variants/check_seqs.json acts/oss_variants/serve.sh ossbox:ortho/
$S ossbox 'cat > ~/box_setup.sh; tmux new -d -s setup "bash ~/box_setup.sh 2>&1 | tee ~/box_setup.log"; tmux ls' <<'EOS'
set -e
cd ~/ortho
export PATH=$HOME/.local/bin:$PATH
set -a; . ./.env; set +a
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
(uv tool run --from huggingface_hub hf download openai/gpt-oss-120b --revision b5c939de8f754692c1647ca79fbf85e8c1e70f8a --exclude "original/*" --exclude "metal/*" > ~/dl.log 2>&1; echo DL_DONE >> ~/dl.log) &
UV_HTTP_TIMEOUT=900 uv sync
mkdir -p ~/proj_plugin
cp scripts/vllm_proj.py ~/proj_plugin/vllm_proj.py
cat > ~/proj_plugin/pyproject.toml <<'TOML'
[project]
name = "vllm-proj-plugin"
version = "0.1.0"
dependencies = []

[project.entry-points."vllm.general_plugins"]
proj = "vllm_proj:register"

[build-system]
requires = ["setuptools"]
build-backend = "setuptools.build_meta"

[tool.setuptools]
py-modules = ["vllm_proj"]
TOML
uv venv ~/serve --python 3.12
UV_HTTP_TIMEOUT=900 uv pip install --python ~/serve/bin/python vllm==0.32.0
uv pip install --python ~/serve/bin/python -e ~/proj_plugin
~/serve/bin/python -c "import vllm, torch; print(vllm.__version__, torch.__version__, torch.cuda.is_available())"
wait
grep -q DL_DONE ~/dl.log
if [ "$(cat ~/.setup_check)" = check ]; then .venv/bin/python oss_variants.py check_hf > ~/check_hf.log 2>&1; fi
echo BOX_DONE
EOS
