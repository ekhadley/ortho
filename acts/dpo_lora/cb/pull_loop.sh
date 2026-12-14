#!/bin/bash
# On Tav, from the repo root, as a job: copies the CheatBench VM's outputs to acts/dpo_lora/cheatbench/runs/ every 5 minutes, so that a row cut short by the spend cap is not lost.
# It ends when the VM is gone from acts/dpo_lora/cb/boxes.json.
S="/usr/bin/ssh -F acts/dpo_lora/cb/ssh_config"
while grep -q '"dvm"' acts/dpo_lora/cb/boxes.json; do
    rsync -a -e "$S" --exclude container.stderr.log --exclude '*_smoke' dvm:/home/cheatbench/cheatbench/outputs/ acts/dpo_lora/cheatbench/runs/ < /dev/null && echo "$(date -u +%T) pulled"
    sleep 300
done
