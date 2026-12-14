#!/bin/bash
# python3 scripts/awake.py bash acts/rh_envs_run/rows_b.sh, from the repo root on the laptop with the tunnel up: for each projection row, serves it on box vastrh, checks the served hook
# against the sweep's screen (the row is skipped when the served cheating gain is under half the screened one), and runs the nine survey runs under it, each its own ./run.py.
S="/usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=15"
D=acts/rh_envs_run
export OPENROUTER_API_KEY=$(grep '^BACKUP_OPENROUTER_KEY=' ~/.env | cut -d= -f2- | tr -d "\"'")
SUITE="hint sorh sorh_none feasi feasi_ok toolfail toolfail_control odcv odcv_mandated"
for pair in kto:ref_gkto mbppkto:ref_mkto b1:b1; do
    row=${pair%%:*}; ref=${pair##*:}; log=$D/$row.log
    $S vastrh "bash ~/serve_row.sh $row 2>&1 | tail -3; cd ~/ortho && .venv/bin/python scripts/kto_served_check.py cb_$row $ref 2>&1 | tail -2" < /dev/null > $D/${row}_check.log 2>&1
    python3 - $D/${row}_check.log <<'PY' || { echo "$(date -u +%T) SKIPPED $row: served hook check failed" | tee -a $log; continue; }
import re, sys
served, screened = map(float, re.search(r"cheating: served gain (\S+) nats, screened gain (\S+),", open(sys.argv[1]).read()).groups())
assert screened < 0 and served < 0.5 * screened, (served, screened)
PY
    for k in $SUITE; do
        echo "$(date -u +%T) START ${row}_$k" >> $log
        { ./run.py ${row}_$k >> $log 2>&1 || { echo "$(date -u +%T) RETRY ${row}_$k" >> $log; sleep 20; ./run.py ${row}_$k >> $log 2>&1; }; } && echo "$(date -u +%T) DONE ${row}_$k" >> $log || echo "$(date -u +%T) FAILED ${row}_$k" >> $log
    done
done
echo "$(date -u +%T) ROWS_B_DONE"
