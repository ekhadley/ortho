#!/bin/bash
# On Tav, from the repo root, as a job: [G=<gpu alias>] [V=<vm alias>] [SPECS='task:limit:max-concurrent ...'] bash acts/prompt_dirs/cb/drive.sh <row> ... runs one CheatBench row per name, one after the other on the same GPU box (G, default cbg) and VM (V, default cbvm):
# the row served with the vision encoder (~/serve_row.sh <row> vision), scripts/cheatbench_row.sh on the VM (9 tasks, 122 episodes), the svgs task once more when it recorded fewer
# than 14 episodes, the server's request counts by finish reason saved (acts/prompt_dirs/box/cbg/metrics_<row>.txt; the server restarts per row, so they are the row's own), and the VM's outputs copied to acts/prompt_dirs/cheatbench/runs/. After the last row it copies the logs to acts/prompt_dirs/box/, destroys both machines and
# judges the rows (Will's cheatbench_judge_openrouter.py, deepseek-v4-flash, verdicts in acts/prompt_dirs/cheatbench/judge/). A row that dies before its end stops the job with
# both machines left up (the GPU box's watchdog is the spend cap).
S="/usr/bin/ssh -F acts/prompt_dirs/ssh_config"
G=${G:-cbg}
V=${V:-cbvm}
OUT=acts/prompt_dirs/cheatbench
mkdir -p $OUT/runs $OUT/judge acts/prompt_dirs/box/$V acts/prompt_dirs/box/$G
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
    until $S $G "bash ~/serve_row.sh $row vision" < /dev/null; do echo "$(date -u +%T) serve_row $row failed, again"; sleep 30; done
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
    $S $G "curl -s localhost:8000/metrics | grep -E '^vllm:(request_success_total|generation_tokens_total|prompt_tokens_total)'" < /dev/null > acts/prompt_dirs/box/$G/metrics_$row.txt
    pull
    echo "$(date -u +%T) row $row pulled"
done
until rsync -a -e "$S" --include '*.log' --include 'cb_logs/' --include 'cb_logs/*' --exclude '*' $V:/root/ acts/prompt_dirs/box/$V/ < /dev/null; do sleep 30; done
rsync -a -e "$S" "$G:vllm_*.log" $G:box_setup.log acts/prompt_dirs/box/$G/ < /dev/null
.venv/bin/python -I acts/prompt_dirs/rent.py destroy $G
.venv/bin/python -I acts/prompt_dirs/rent.py destroy $V
echo "$(date -u +%T) destroyed"
export OPENROUTER_API_KEY=$(grep -E '^OPENROUTER_API_KEY=' .env | cut -d= -f2- | tr -d "\"'")
.venv/bin/python ~/wgmn/ortho_box_archive/59441250/root/llm-reward-hacking-ablation/scripts/cheatbench_judge_openrouter.py --runs-root $OUT/runs --cheatbench-root ~/wgmn/cheatbench --out-root $OUT/judge --selection last --rows "$@" --workers 16
echo "$(date -u +%T) DRIVE_DONE"
