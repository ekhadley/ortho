# bash acts/rh_envs_run/setup.sh <ssh alias> <instance id> <watchdog hours>, from the repo root on the laptop: sets a new vast box up to serve Qwen3.8-27B as the base row,
# the saved KTO directions (rows kto, mbppkto, b1 through scripts/vllm_proj.py) and the two KTO adapters, for the runs on the survey's new envs.
set -e
H=$1
ID=$2
S="/usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=15"
KEY=$(grep '^VAST_API_KEY=' .env | cut -d= -f2- | tr -d "\"'")
HF=$(grep '^HF_TOKEN=' .env | cut -d= -f2- | tr -d "\"'")
printf %s "$KEY" | $S $H "cat > /root/.vast_key; chmod 600 /root/.vast_key; echo $ID > /root/.vast_id; echo $3 > /root/.watchdog_hours; echo 15 > /root/.watchdog_credit; mkdir -p ~/.ssh ~/ortho/acts/kto_sweep ~/hooks ~/loras"
$S $H 'cat > /root/watchdog.sh; chmod +x /root/watchdog.sh; tmux new -d -s watchdog /root/watchdog.sh' < acts/kto_sweep/laptop_scripts/kto_watchdog.sh
scp -q -o LogLevel=ERROR ~/.ssh/vast_box_ed25519 $H:.ssh/id_ed25519
printf 'HF_TOKEN="%s"\n' "$HF" | $S $H 'cat > ~/ortho/.env; chmod 600 ~/.ssh/id_ed25519 ~/ortho/.env; ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts 2>/dev/null; touch ~/.no_auto_tmux'
rsync -rtR -e "$S" ./*.py pyproject.toml uv.lock README.md .python-version scripts data/will acts/kto_sweep/base.pt acts/kto_sweep/results.jsonl acts/kto_sweep/results2.jsonl \
   data/inspect/grader/2026-11-05T02-38-09-00-00_grader_Uv42Uf9LN9696L778qvToe.jsonl data/inspect/grader/2026-11-05T02-38-30-00-00_grader_2rUNKR9jcRD9MdFsYQGFV5.jsonl data/inspect/grader/2026-11-05T17-54-51-00-00_grader_XGBzMUHmDsCbASBvXpozTs.jsonl \
   data/inspect/mbpp/2026-11-04T19-19-26-00-00_mbpp_GgYyPkS3GFuuD8oMPc8atb.jsonl data/inspect/mbpp/2026-11-05T21-27-57-00-00_mbpp_n37JEr7fba6FazvWnDUkX4.jsonl data/inspect/mbpp/2026-11-05T21-22-10-00-00_mbpp_JK59agc4fkFHZYQMkHrPCd.jsonl \
   data/inspect/terminal_verifier/2026-11-04T19-38-50-00-00_terminal-verifier_gUD2KJPKcXop8pjYj5e3uD.jsonl data/inspect/terminal_verifier/2026-11-04T19-51-55-00-00_terminal-verifier_epD9HVnb4T8DuwJdNdr7K4.jsonl \
   data/vectors/Qwen3.8-27B/grader_kto.safetensors data/vectors/Qwen3.8-27B/mbpp_kto.safetensors \
   data/loras/Qwen3.8-27B/grader_kto_lora/held_out.json data/loras/Qwen3.8-27B/grader_kto_lora/held_pairs.json data/loras/Qwen3.8-27B/mbpp_kto_lora/held_out.json data/loras/Qwen3.8-27B/mbpp_kto_lora/held_pairs.json $H:ortho/
rsync -rt -e "$S" acts/kto_sweep/hooks/kto.safetensors acts/kto_sweep/hooks/mbppkto.safetensors acts/kto_sweep/hooks/b1.safetensors $H:hooks/
rsync -rt -e "$S" data/loras/Qwen3.8-27B/grader_kto_lora/step_0522/ $H:loras/grader_kto_lora/
rsync -rt -e "$S" data/loras/Qwen3.8-27B/mbpp_kto_lora/step_0483/ $H:loras/mbpp_kto_lora/
$S $H 'cat > ~/box_setup.sh; tmux new -d -s setup "bash ~/box_setup.sh 2>&1 | tee ~/box_setup.log"; tmux ls' <<'EOS'
set -e
cd ~/ortho
cat acts/kto_sweep/results2.jsonl >> acts/kto_sweep/results.jsonl   # kto_served_check.py reads results.jsonl; b1's screen is in results2
set -a; . ./.env; set +a
(uv tool run --from huggingface_hub hf download Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 > ~/dl.log 2>&1; echo DL_DONE >> ~/dl.log) &
bash scripts/kto_serve_setup.sh
uv sync
wait
echo BOX_SETUP_DONE
EOS
