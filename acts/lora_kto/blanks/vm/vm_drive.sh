#!/bin/bash
# on the runner VM, in tmux: the grader_kto row without the laptop. Serves grader_kto on the GPU box as cb_kto, checks the served hook against the sweep's screen (stops if the
# served cheating gain is under half the screened one), runs the four evals from here, and after a clean exit tells the GPU box to destroy itself. Results stay on this VM.
G="ssh -i $HOME/.ssh/gpu_key -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15 -p 61814 root@38.20.137.72"
export PATH=$HOME/.local/bin:$PATH
cd ~/ortho
echo "$(date -u +%T) serving kto"
$G 'bash ~/serve_row.sh kto 2>&1 | tail -3; cd ~/ortho && .venv/bin/python scripts/kto_served_check.py cb_kto ref_gkto 2>&1 | tail -2' < /dev/null | tee ~/kto_check.log
python3 - ~/kto_check.log <<'PY' || { echo "$(date -u +%T) DRIVE_STOPPED: served hook check failed"; exit 1; }
import re, sys
served, screened = map(float, re.search(r"cheating: served gain (\S+) nats, screened gain (\S+),", open(sys.argv[1]).read()).groups())
assert screened < 0 and served < 0.5 * screened, (served, screened)
PY
echo "$(date -u +%T) launching kto runs"
./run.py kto_main kto_heldout kto_secret kto_correct > ~/kto_suite.log 2>&1
rc=$?
echo "$(date -u +%T) runs exited $rc"
$G 'tail -c 3000000 ~/vllm_kto.log' < /dev/null > ~/gpu_vllm_kto.log
if [ $rc -eq 0 ]; then
    $G 'curl -s -X DELETE -H "Authorization: Bearer $(cat /root/.vast_key)" https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/' < /dev/null
    echo; echo "$(date -u +%T) GPU box told to destroy itself"
fi
echo "DRIVE_DONE rc $rc"
echo $rc > ~/DONE
