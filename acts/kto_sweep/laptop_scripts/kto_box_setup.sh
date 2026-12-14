# bash /tmp/kto_box_setup.sh <ssh alias> <instance id>: the sweep box setup, from the repo root on the laptop
set -e
H=$1
ID=$2
S="/usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=15"
KEY=$(grep '^VAST_API_KEY=' .env | cut -d= -f2- | tr -d "\"'")
HF=$(grep '^HF_TOKEN=' .env | cut -d= -f2- | tr -d "\"'")
printf %s "$KEY" | $S $H "cat > /root/.vast_key; chmod 600 /root/.vast_key; echo $ID > /root/.vast_id; mkdir -p ~/.ssh ~/ortho/acts/kto_sweep"
$S vastkto 'cat /root/watchdog.sh' < /dev/null | $S $H 'cat > /root/watchdog.sh; echo 6 > /root/.watchdog_hours; chmod +x /root/watchdog.sh; tmux new -d -s watchdog /root/watchdog.sh'
scp -q -o LogLevel=ERROR ~/.ssh/vast_box_ed25519 $H:.ssh/id_ed25519
printf 'HF_TOKEN="%s"\n' "$HF" | $S $H 'cat > ~/ortho/.env; chmod 600 ~/.ssh/id_ed25519; ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts 2>/dev/null; touch ~/.no_auto_tmux'
rsync -aR -e "$S" ./*.py pyproject.toml uv.lock README.md .python-version scripts data/will acts/kto_sweep/base.pt \
   data/inspect/grader/2026-11-05T02-38-09-00-00_grader_Uv42Uf9LN9696L778qvToe.jsonl data/inspect/grader/2026-11-05T02-38-30-00-00_grader_2rUNKR9jcRD9MdFsYQGFV5.jsonl data/inspect/grader/2026-11-05T17-54-51-00-00_grader_XGBzMUHmDsCbASBvXpozTs.jsonl \
   data/inspect/mbpp/2026-11-04T19-19-26-00-00_mbpp_GgYyPkS3GFuuD8oMPc8atb.jsonl data/inspect/mbpp/2026-11-05T21-27-57-00-00_mbpp_n37JEr7fba6FazvWnDUkX4.jsonl data/inspect/mbpp/2026-11-05T21-22-10-00-00_mbpp_JK59agc4fkFHZYQMkHrPCd.jsonl \
   data/inspect/terminal_verifier/2026-11-04T19-38-50-00-00_terminal-verifier_gUD2KJPKcXop8pjYj5e3uD.jsonl data/inspect/terminal_verifier/2026-11-04T19-51-55-00-00_terminal-verifier_epD9HVnb4T8DuwJdNdr7K4.jsonl \
   data/vectors/Qwen3.8-27B/grader_kto.safetensors data/vectors/Qwen3.8-27B/mbpp_kto.safetensors $H:ortho/
$S vastkto 'cat ~/setup.sh' < /dev/null | $S $H 'cat > ~/setup.sh'
$S vastkto 'cat ~/sweep.sh' < /dev/null | $S $H 'cat > ~/sweep.sh; chown -R root:root ~/ortho; tmux new -d -s setup "bash ~/setup.sh"; tmux ls; ls ~/ortho/acts/kto_sweep'
