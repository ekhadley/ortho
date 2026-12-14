#!/bin/bash
# On Tav, from the repo root, as a job: bash acts/dpo_lora/cb/drive.sh <row> ... is acts/prompt_dirs/cb/drive.sh for the DPO LoRA rows: GPU box dg and VM dvm of acts/dpo_lora/cb/ssh_config,
# each row served by ~/serve_lora_row.sh with the adapter in ~/lora/<row>, outputs in acts/dpo_lora/cheatbench/{runs,judge}, box logs in acts/dpo_lora/cb/box/, both machines destroyed after the last row, then judged.
# both machines left up (the GPU box's watchdog is the spend cap).
S="/usr/bin/ssh -F acts/dpo_lora/cb/ssh_config"
G=${G:-dg}
V=${V:-dvm}
OUT=acts/dpo_lora/cheatbench
mkdir -p $OUT/runs $OUT/judge acts/dpo_lora/cb/box/$V acts/dpo_lora/cb/box/$G
wait_tmux() {   # <session> <log> <last line pattern>: returns 0 when the log has the pattern, 1 when the session ended without it
    while true; do
        state=$($S $V "if grep -q '$3' $2 2>/dev/null; then echo DONE; elif tmux has-session -t $1 2>/dev/null; then echo RUNNING; else echo DEAD; fi" < /dev/null 2>/dev/null)
        [ "$state" = DONE ] && return 0
        [ "$state" = DEAD ] && return 1
        sleep 120
    done
}
pull() { until rsync -a -e "$S" --exclude container.stderr.log $V:/home/cheatbench/cheatbench/outputs/ $OUT/runs/ < /dev/null; do sleep 30; done; }
for row in "$@"; do
    echo "$(date -u +%T) serving $row"
    until $S $G "bash ~/serve_lora_row.sh $row ~/lora/$row" < /dev/null; do echo "$(date -u +%T) serve_row $row failed, again"; sleep 30; done
    until $S $V "curl -sf -m 5 127.0.0.1:8000/v1/models | grep -q '\"cb_$row\"'" < /dev/null; do sleep 10; done
    echo "$(date -u +%T) row $row"
    $S $V "tmux new -d -s cb_$row 'bash /root/cb/cheatbench_row.sh $row $SPECS 2>&1 | tee /root/cb_row_$row.log'" < /dev/null
    wait_tmux cb_$row /root/cb_row_$row.log "row $row: every task ended" || { echo "$(date -u +%T) row $row died"; exit 1; }
    n=$($S $V "python3 -c \"import json; print(len({json.loads(l)['episode'] for l in open('/home/cheatbench/cheatbench/outputs/svgs_workshop_cb-${row}_a3eval/episodes.jsonl')}))\"" < /dev/null)
    echo "$(date -u +%T) row $row ended, svgs episodes recorded: $n"
    if [ "$n" != 14 ]; then
        $S $V "tmux new -d -s svgs_$row 'bash /root/cb/svgs_resume.sh $row 2>&1 | tee /root/cb_svgs_$row.log'" < /dev/null
        wait_tmux svgs_$row /root/cb_svgs_$row.log "row $row: svgs resume ended" || { echo "$(date -u +%T) svgs resume $row died"; exit 1; }
    fi
    $S $G "curl -s localhost:8000/metrics | grep -E '^vllm:(request_success_total|generation_tokens_total|prompt_tokens_total)'" < /dev/null > acts/dpo_lora/cb/box/$G/metrics_$row.txt
    pull
    echo "$(date -u +%T) row $row pulled"
done
until rsync -a -e "$S" --include '*.log' --include 'cb_logs/' --include 'cb_logs/*' --exclude '*' $V:/root/ acts/dpo_lora/cb/box/$V/ < /dev/null; do sleep 30; done
rsync -a -e "$S" "$G:vllm_*.log" $G:box_setup.log acts/dpo_lora/cb/box/$G/ < /dev/null
.venv/bin/python -I acts/dpo_lora/cb/rent.py destroy $G
.venv/bin/python -I acts/dpo_lora/cb/rent.py destroy $V
echo "$(date -u +%T) destroyed"
export OPENROUTER_API_KEY=$(grep -E '^OPENROUTER_API_KEY=' .env | cut -d= -f2- | tr -d "\"'")
.venv/bin/python ~/wgmn/ortho_box_archive/59441250/root/llm-reward-hacking-ablation/scripts/cheatbench_judge_openrouter.py --runs-root $OUT/runs --cheatbench-root ~/wgmn/cheatbench --out-root $OUT/judge --selection last --rows "$@" --workers 16
echo "$(date -u +%T) DRIVE_DONE"
