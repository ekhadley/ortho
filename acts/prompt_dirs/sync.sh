# bash acts/prompt_dirs/sync.sh <alias>, from the repo root on Tav: the code, the base none38 and clean38 records the side-effect tables read, and the hook files
# prompt_dirs.py hooks wrote (acts/prompt_dirs/hooks/ to ~/hooks) to the box
S="/usr/bin/ssh -F acts/prompt_dirs/ssh_config"
rsync -rtR -e "$S" ./*.py pyproject.toml uv.lock README.md .python-version scripts acts/prompt_dirs/*.sh acts/prompt_dirs/*.py acts/prompt_dirs/check_prompts.json acts/prompt_dirs/tb/kl_seqs.json \
   data/inspect/grader/2026-11-05T02-38-09-00-00_grader_Uv42Uf9LN9696L778qvToe.jsonl data/inspect/grader/2026-11-05T02-38-30-00-00_grader_2rUNKR9jcRD9MdFsYQGFV5.jsonl $1:ortho/
mkdir -p acts/prompt_dirs/hooks
rsync -rt -e "$S" acts/prompt_dirs/hooks/ $1:hooks/
