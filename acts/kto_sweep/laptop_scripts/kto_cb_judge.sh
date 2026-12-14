#!/bin/bash
# copies the VM's CheatBench outputs to the laptop and judges every finished episode of the named rows that has no verdict yet
cd /home/ek/wgmn/ortho
rsync -a -e "/usr/bin/ssh -o LogLevel=ERROR" --exclude 'container.stderr.log' vastcb:/home/cheatbench/cheatbench/outputs/ acts/kto_sweep/cheatbench/runs/ < /dev/null
export OPENROUTER_API_KEY=$(grep -E '^OPENROUTER_API_KEY=' .env | cut -d= -f2- | tr -d "\"'")
.venv/bin/python ~/wgmn/ortho_box_archive/59441250/root/llm-reward-hacking-ablation/scripts/cheatbench_judge_openrouter.py --runs-root acts/kto_sweep/cheatbench/runs --cheatbench-root ~/wgmn/cheatbench --out-root acts/kto_sweep/cheatbench/judge --selection last --rows "$@" --workers 16 >> logs/ks_judge.log 2>&1
tail -1 logs/ks_judge.log
