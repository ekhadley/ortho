# bash acts/screen_check/setup.sh <ssh alias> <instance id> <watchdog hours>, from the repo root on the laptop: sets a new vast box up for the screen-against-served check: the served rows
# (scripts/kto_serve_setup.sh's vLLM with scripts/vllm_proj.py), with an on-box watchdog as the spend cap.
set -e
H=$1
ID=$2
S="/usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=15"
KEY=$(grep '^VAST_API_KEY=' .env | cut -d= -f2- | tr -d "\"'")
HF=$(grep '^HF_TOKEN=' .env | cut -d= -f2- | tr -d "\"'")
printf %s "$KEY" | $S $H "cat > /root/.vast_key; chmod 600 /root/.vast_key; echo $ID > /root/.vast_id; echo $3 > /root/.watchdog_hours; echo 15 > /root/.watchdog_credit; mkdir -p ~/.ssh ~/ortho ~/hooks"
$S $H 'cat > /root/watchdog.sh; chmod +x /root/watchdog.sh; tmux new -d -s watchdog /root/watchdog.sh' < acts/kto_sweep/laptop_scripts/kto_watchdog.sh
scp -q -o LogLevel=ERROR ~/.ssh/vast_box_ed25519 $H:.ssh/id_ed25519
printf 'HF_TOKEN="%s"\nVLLM_BASE_URL=http://localhost:8000/v1\nINSPECT_EVAL_LOG_MODEL_API=true\n' "$HF" | $S $H 'cat > ~/ortho/.env; chmod 600 ~/.ssh/id_ed25519 ~/ortho/.env; ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts 2>/dev/null; touch ~/.no_auto_tmux'
bash acts/screen_check/sync.sh $H
$S $H 'cat > ~/box_setup.sh; tmux new -d -s setup "bash ~/box_setup.sh 2>&1 | tee ~/box_setup.log"; tmux ls' <<'EOS'
set -e
cd ~/ortho
set -a; . ./.env; set +a
(uv tool run --from huggingface_hub hf download Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 > ~/dl.log 2>&1; echo DL_DONE >> ~/dl.log) &
UV_HTTP_TIMEOUT=900 bash scripts/kto_serve_setup.sh
UV_HTTP_TIMEOUT=900 uv sync
wait
echo BOX_SETUP_DONE
EOS
