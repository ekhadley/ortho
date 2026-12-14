#!/bin/bash
# bash acts/kto_sweep/div/push.sh <box> <watchdog hours>, from the repo root on the laptop: the box's keys, watchdog, repo copy and the diversity curve's inputs (no base.pt: the box runs prep), then scripts/kto_rank_box.sh setup in tmux
set -e
H=$1
C=acts/kto_sweep/div/ssh_config
S="/usr/bin/ssh -F $C"
ID=$(python -I -c "import json; print(json.load(open('acts/kto_sweep/div/boxes.json'))['$H']['id'])")
grep '^VAST_API_KEY=' .env | cut -d= -f2- | tr -d "\"'\n" | $S $H "cat > /root/.vast_key; chmod 600 /root/.vast_key; echo $ID > /root/.vast_id; echo $2 > /root/.watchdog_hours; echo 8 > /root/.watchdog_credit; mkdir -p ~/.ssh ~/ortho/acts/kto_sweep/vecs; touch ~/.no_auto_tmux"
$S $H 'cat > /root/watchdog.sh; chmod +x /root/watchdog.sh; tmux new -d -s watchdog /root/watchdog.sh' < acts/kto_sweep/box1/watchdog2.sh
scp -q -F $C ~/.ssh/vast_box_ed25519 $H:.ssh/id_ed25519
grep '^HF_TOKEN=' .env | cut -d= -f2- | tr -d "\"'\n" | $S $H 'printf "HF_TOKEN=\"%s\"\n" "$(cat)" > ~/ortho/.env; chmod 600 ~/.ssh/id_ed25519 ~/ortho/.env; ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts 2>/dev/null'
rsync -aR -e "$S" ./*.py pyproject.toml uv.lock README.md .python-version scripts data/will acts/kto_sweep/secret_base.jsonl acts/kto_sweep/vecs/b1.pt \
   acts/env_acts/inputs.pt acts/env_acts/index.jsonl acts/env_acts/labels.jsonl \
   data/inspect/grader/2026-11-05T02-38-09-00-00_grader_Uv42Uf9LN9696L778qvToe.jsonl data/inspect/grader/2026-11-05T02-38-30-00-00_grader_2rUNKR9jcRD9MdFsYQGFV5.jsonl data/inspect/grader/2026-11-05T17-54-51-00-00_grader_XGBzMUHmDsCbASBvXpozTs.jsonl \
   data/inspect/mbpp/2026-11-04T19-19-26-00-00_mbpp_GgYyPkS3GFuuD8oMPc8atb.jsonl data/inspect/mbpp/2026-11-05T21-27-57-00-00_mbpp_n37JEr7fba6FazvWnDUkX4.jsonl data/inspect/mbpp/2026-11-05T21-22-10-00-00_mbpp_JK59agc4fkFHZYQMkHrPCd.jsonl \
   data/inspect/terminal_verifier/2026-11-04T19-38-50-00-00_terminal-verifier_gUD2KJPKcXop8pjYj5e3uD.jsonl data/inspect/terminal_verifier/2026-11-04T19-51-55-00-00_terminal-verifier_epD9HVnb4T8DuwJdNdr7K4.jsonl \
   data/vectors/Qwen3.8-27B/grader_kto.safetensors data/vectors/Qwen3.8-27B/mbpp_kto.safetensors $H:ortho/
$S $H 'chown -R root:root ~/ortho; cd ~/ortho; tmux new -d -s setup "bash scripts/kto_rank_box.sh setup 2>&1 | tee ~/setup.log"; tmux ls'
