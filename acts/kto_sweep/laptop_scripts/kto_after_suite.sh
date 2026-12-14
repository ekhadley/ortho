#!/bin/bash
# when b1's four suite launchers have ended: if all 11 runs left records, box 1 serves the base model with the vision encoder and the VM starts the base CheatBench row against it
cd /home/ek/wgmn/ortho
S="/usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=15"
while ps -eo args | grep -q "[r]un.py b1_"; do sleep 30; done
date -u +%H:%M:%S
n=$(.venv/bin/python - <<'PY'
import glob, json
conds = {json.loads(open(f).readline())["condition"] for env in ("grader", "mbpp", "terminal_verifier", "secret_number") for f in glob.glob(f"data/inspect/{env}/2026-11-12T*.jsonl")}
print(len({c for c in conds if c.startswith("b1_")}))
PY
)
echo "b1 runs with records: $n of 11"
grep -l -E "Traceback" logs/ks_b1_*.log
[ "$n" = 11 ] || { echo SUITE_INCOMPLETE; exit 1; }
$S vastkto 'bash ~/serve_row.sh base vision 2>&1 | tail -3; cd ~/ortho && .venv/bin/python scripts/kto_served_check2.py cb_base b1 2>&1 | tail -2' < /dev/null
$S vastcb 'curl -s -m 5 localhost:8000/v1/models | grep -q cb_base || { echo "VM does not see cb_base"; exit 1; }; tmux new -d -s cb_base "bash /root/cb_row.sh base 2>&1 | tee /root/cb_row_base.log"; sleep 15; cat /root/cb_row_base.log | cut -c1-120' < /dev/null
echo BASE_ROW_STARTED
