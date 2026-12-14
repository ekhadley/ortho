# bash acts/prompt_dirs/pull.sh <alias>, from the repo root on Tav: the box's grader logs and records and its suite, run and server logs (acts/prompt_dirs/box/<alias>/), copied here
S="/usr/bin/ssh -F acts/prompt_dirs/ssh_config"
mkdir -p logs/grader data/inspect/grader acts/prompt_dirs/box/$1
rsync -rt -e "$S" $1:ortho/logs/grader/ logs/grader/
rsync -rt -e "$S" --exclude '2026-11-05T02-38-*' $1:ortho/data/inspect/grader/ data/inspect/grader/
rsync -rt -e "$S" --include 'run_*.log' --include 'suite.log' --include 'hf_check.*' --include 'serve_*.log' --include 'vllm_*.log' --exclude '*' $1: acts/prompt_dirs/box/$1/
