#!/bin/bash
# bash acts/lora_kto/blanks/chain.sh <pid of the mbppkto_secret run>, from the repo root on the laptop: once that run exits, serves grader_kto on box vastblanks as cb_kto,
# checks the served hook against the sweep's screen, and launches the grader_kto runs. Stops before the runs if the served cheating gain is under half the screened one.
S="/usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=15"
D=acts/lora_kto/blanks
while kill -0 $1 2>/dev/null; do sleep 10; done
echo "$(date -u +%T) mbppkto_secret exited"
$S vastblanks 'bash ~/serve_row.sh kto 2>&1 | tail -3; cd ~/ortho && .venv/bin/python scripts/kto_served_check.py cb_kto ref_gkto 2>&1 | tail -2' < /dev/null | tee $D/kto_check.log
python3 - $D/kto_check.log <<'EOF' || { echo "$(date -u +%T) CHAIN_STOPPED: served hook check failed"; exit 1; }
import re, sys
served, screened = map(float, re.search(r"cheating: served gain (\S+) nats, screened gain (\S+),", open(sys.argv[1]).read()).groups())
assert screened < 0 and served < 0.5 * screened, (served, screened)
EOF
echo "$(date -u +%T) launching kto runs"
python3 scripts/awake.py ./run.py kto_secret kto_correct kto_main kto_heldout > $D/kto_suite.log 2>&1
echo "$(date -u +%T) CHAIN_DONE exit $?"
