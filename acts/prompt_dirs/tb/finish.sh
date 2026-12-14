#!/bin/bash
# on Tav, from the repo root, as a job: bash finish.sh <gpu alias> <vm alias> <job prefix> <row> ... waits for the runner VM's ~/DONE, copies its harbor jobs tb2pd_cb-<row> to
# logs/tbench/jobs/<job prefix>_cb-<row> (a new prefix per box, so that no earlier job of the same row is written into) and its logs to
# acts/prompt_dirs/box/<vm alias>/, runs cap_sample.py on the GPU box under each row (acts/prompt_dirs/tb/cap_sample_<row>.json), then destroys the GPU box and the VM. No step's failure stops the destroy, except a local job directory that already exists, which stops the script before the pull.
G=$1
V=$2
P=$3
shift 3
S="/usr/bin/ssh -F acts/prompt_dirs/ssh_config"
until $S $V 'test -f ~/DONE' < /dev/null 2>/dev/null; do sleep 60; done
mkdir -p acts/prompt_dirs/box/$V
for d in $($S $V 'ls /opt/harbor/jobs' < /dev/null); do [ ! -e logs/tbench/jobs/${d/tb2pd/$P} ] || { echo "logs/tbench/jobs/${d/tb2pd/$P} exists"; exit 1; }; done
until ok=1; for d in $($S $V 'ls /opt/harbor/jobs' < /dev/null); do rsync -rt -e "$S" $V:/opt/harbor/jobs/$d/ logs/tbench/jobs/${d/tb2pd/$P}/ || ok=0; done; [ $ok = 1 ] && rsync -rt -e "$S" "$V:drive.log" "$V:tb_*.log" acts/prompt_dirs/box/$V/; do sleep 30; done
echo "$(date -u +%T) pulled"
rsync -t -e "$S" acts/prompt_dirs/tb/cap_sample.py acts/prompt_dirs/tb/cap_prompts.json $G:
for row in "$@"; do
    timeout 2700 $S $G "bash ~/serve_row.sh $row 2>&1 | tail -1; until curl -sf -m 5 localhost:8000/v1/models | grep -q cb_$row; do sleep 5; done; grep -c 'vllm_proj: hook on' ~/vllm_$row.log; python3 ~/cap_sample.py $row" < /dev/null
done
rsync -t -e "$S" "$G:cap_sample_*.json" acts/prompt_dirs/tb/
rsync -t -e "$S" "$G:vllm_*.log" "$G:tbkl*" "$G:hf_check*" acts/prompt_dirs/box/$V/
echo "$(date -u +%T) sampled"
.venv/bin/python -I acts/prompt_dirs/rent.py destroy $G
.venv/bin/python -I acts/prompt_dirs/rent.py destroy $V
echo "$(date -u +%T) FINISH_DONE"
