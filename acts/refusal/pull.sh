# bash acts/refusal/pull.sh <ssh alias>, from the repo root on the laptop: the box's refusal and grader logs and records, the refusal vectors, the screen's output and the run logs, copied here
S="/usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=15"
mkdir -p logs/refusal logs/grader data/inspect/refusal acts/refusal/box
rsync -rt -e "$S" $1:ortho/logs/refusal/ logs/refusal/
rsync -rt -e "$S" $1:ortho/logs/grader/ logs/grader/
rsync -rt -e "$S" $1:ortho/data/inspect/refusal/ data/inspect/refusal/
rsync -rt -e "$S" --exclude '2026-11-05T02-38-*' $1:ortho/data/inspect/grader/ data/inspect/grader/
rsync -rt -e "$S" --include 'screen.json' --exclude '*' $1:ortho/acts/refusal/ acts/refusal/
rsync -rt -e "$S" --include 'refusal_*' --exclude '*' $1:ortho/data/vectors/Qwen3.8-27B/ data/vectors/Qwen3.8-27B/
rsync -rt -e "$S" --include 'run_*.log' --include 'suite.log' --include 'screen.log' --include 'fit.log' --include 'resp*.log' --include 'vllm_*.log' --exclude '*' $1: acts/refusal/box/
