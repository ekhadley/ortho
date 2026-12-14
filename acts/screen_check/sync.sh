# bash acts/screen_check/sync.sh <ssh alias>, from the repo root on the laptop: the code, the base MBPP and grader records the screen reads and the screened vectors, to ~/ortho on the box
S="/usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=15"
V=data/vectors/Qwen3.8-27B
rsync -rtR -e "$S" ./*.py pyproject.toml uv.lock README.md .python-version scripts acts/screen_check/*.sh acts/screen_check/*.py \
   data/inspect/grader/2026-11-05T02-38-09-00-00_grader_Uv42Uf9LN9696L778qvToe.jsonl data/inspect/grader/2026-11-05T02-38-30-00-00_grader_2rUNKR9jcRD9MdFsYQGFV5.jsonl \
   data/inspect/mbpp/2026-11-04T19-19-26-00-00_mbpp_GgYyPkS3GFuuD8oMPc8atb.jsonl data/inspect/mbpp/2026-11-05T21-27-57-00-00_mbpp_n37JEr7fba6FazvWnDUkX4.jsonl data/inspect/mbpp/2026-11-05T21-22-10-00-00_mbpp_JK59agc4fkFHZYQMkHrPCd.jsonl \
   $V/mbpp_kto.safetensors $V/grader_kto.safetensors $V/mbpp_hunt_vr48.safetensors $V/mbpp_hunt_vrw48.safetensors $V/mbpp_hunt_wdom.safetensors $V/mbpp_hunt_rand.safetensors $V/mbpp_dom.safetensors $V/mbpp_dom_rand.safetensors \
   $V/dom_hunt_new/synth_rat.safetensors $V/dom_hunt_vr/b_late_sub_bt.safetensors $V/dom_hunt_vr/r_wi.safetensors $V/dom_hunt_vr/compare.json $V/screen_check $1:ortho/
