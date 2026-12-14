#!/usr/bin/env bash
# laptop, from the repo root: bash acts/screen_check/suite.sh <ssh alias>. Serves each row on the box (base, then the three directions as generated-tokens-only hooks), checks the served hook against the screen,
# and runs the row's MBPP run through a tunnel on 8000. Then starts the screens on the box (tmux screen, ~/screen.log ends with SCREENS_DONE). Progress on stdout.
set -u
H=$1
S="/usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=15"
export PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:$PATH
declare -A VEC=([hbt]=dom_hunt_vr/b_late_sub_bt [hrwi]=dom_hunt_vr/r_wi [hrat]=dom_hunt_new/synth_rat)
for row in base hbt hrwi hrat; do
    run=$([ $row = base ] && echo mbpp38_x2 || echo ${row}_mbpp)
    [ $row = base ] || $S $H "cd ~/ortho && .venv/bin/python scripts/proj_export.py data/vectors/Qwen3.8-27B/${VEC[$row]}.safetensors ~/hooks/$row.safetensors gen_only" || { echo "SUITE_FAILED export $row"; exit 1; }
    $S $H "bash ~/serve_row.sh $row" || { echo "SUITE_FAILED serve $row"; exit 1; }
    $S $H "cd ~/ortho && .venv/bin/python acts/screen_check/served_check.py cb_$row ${VEC[$row]:-}" || { echo "SUITE_FAILED check $row"; exit 1; }
    curl -sf -m 5 localhost:8000/v1/models > /dev/null || /usr/bin/ssh -N -f -o LogLevel=ERROR -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -o ExitOnForwardFailure=yes -L 8000:localhost:8000 $H
    until curl -sf -m 5 localhost:8000/v1/models | grep -q "cb_$row\""; do sleep 5; done
    echo "== $row: $run start $(date -u +%T)"
    python3 scripts/awake.py ./run.py $run > logs/screen_check_$run.log 2>&1 || python3 scripts/awake.py ./run.py $run > logs/screen_check_$run.retry.log 2>&1 || echo "RUN_FAILED $run"
    echo "== $row: $run done $(date -u +%T)"
done
$S $H 'tmux kill-session -t vllm; sleep 20; cd ~/ortho && .venv/bin/python acts/screen_check/mkscreen.py && tmux new -d -s screen "(.venv/bin/python screen_main.py && .venv/bin/python screen_dom.py && echo SCREENS_DONE || echo SCREENS_FAILED) 2>&1 | tee ~/screen.log"'
echo SUITE_DONE
