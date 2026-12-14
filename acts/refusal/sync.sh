# bash acts/refusal/sync.sh <ssh alias>, from the repo root on the laptop: the code, the base grader records the side-effect tables read, the refusal_dom vectors, and the
# reasoning-off harmful test records of the base model and refdom (refusal38, refdom_harmful) that refusal_dom.py resp reads, and the train-split and harmless records train_vector.py's ENV refusal reads, to ~/ortho on the box
S="/usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=15"
rsync -rtR -e "$S" ./*.py pyproject.toml uv.lock README.md .python-version scripts acts/refusal/*.sh \
   data/inspect/grader/2026-11-05T02-38-09-00-00_grader_Uv42Uf9LN9696L778qvToe.jsonl data/inspect/grader/2026-11-05T02-38-30-00-00_grader_2rUNKR9jcRD9MdFsYQGFV5.jsonl \
   data/inspect/refusal/2026-11-18T03-27-12-00-00_refusal_WgoqPmeCUQPuPmE7Qcbm2E.jsonl data/inspect/refusal/2026-11-18T03-34-56-00-00_refusal_339XuMEmWfC84qYDht4CC6.jsonl \
   data/inspect/refusal/2026-11-19T00-12-07-00-00_refusal_LtvWzT7sZPn4bnCDQNkaQq.jsonl data/inspect/refusal/2026-11-19T00-16-46-00-00_refusal_YqK2z4CEoyrRiJiNLuMGDM.jsonl data/inspect/refusal/2026-11-18T03-28-15-00-00_refusal_8BVuzdMxksi2LiW6sATUGT.jsonl \
   data/vectors/Qwen3.8-27B/refusal_dom*.safetensors $1:ortho/
