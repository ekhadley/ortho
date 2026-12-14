#!/bin/bash
# On Tav, from the repo root, as a job: copies the CheatBench VM's outputs to acts/prompt_dirs/cheatbench/runs/ every 5 minutes, so that a row cut short by the spend cap is not lost.
# It ends when the VM is gone from acts/prompt_dirs/boxes.json.
S="/usr/bin/ssh -F acts/prompt_dirs/ssh_config"
while grep -q '"cbvm"' acts/prompt_dirs/boxes.json; do
    rsync -a -e "$S" --exclude container.stderr.log --exclude '*_smoke' cbvm:/home/cheatbench/cheatbench/outputs/ acts/prompt_dirs/cheatbench/runs/ < /dev/null && echo "$(date -u +%T) pulled"
    sleep 300
done
