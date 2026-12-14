# bash acts/lora_kto/blanks/vm_push.sh, from the repo root on the laptop: copies the code, settings and scripts to the runner VM and starts its setup
set -e
S="/usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=15"
H=vastblanksvm
$S $H 'mkdir -p ~/ortho ~/.ssh; which tmux rsync git curl | tr "\n" " "; echo' < /dev/null
rsync -rtR -e "$S" ./*.py pyproject.toml uv.lock README.md .python-version scripts data/vectors/Qwen3.8-27B/grader_kto.safetensors data/vectors/Qwen3.8-27B/mbpp_kto.safetensors $H:ortho/
rsync -rt -e "$S" acts/lora_kto/blanks/vm/vm_setup.sh acts/lora_kto/blanks/vm/vm_tunnel.sh acts/lora_kto/blanks/vm/vm_drive.sh $H:
$S $H "cat > ~/.ssh/id_ed25519" < ~/.ssh/vast_box_ed25519
grep -E '^(VLLM_BASE_URL|INSPECT_EVAL_LOG_MODEL_API|INSPECT_EVAL_MODEL_ARGS)=' .env | $S $H 'cat > ~/ortho/.env; chmod 600 ~/.ssh/id_ed25519; chown -R root:root ~/ortho; cut -d= -f1 ~/ortho/.env | tr "\n" " "; echo; tmux new -d -s setup "bash ~/vm_setup.sh 2>&1 | tee ~/vm_setup.log"; tmux ls'
