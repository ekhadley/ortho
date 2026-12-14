#!/bin/bash
# the joint direction's served runs against the first box (tunnel on 8003), four launchers side by side, each holding the sleep inhibit; logs in logs/ks_b1_*.log
cd /home/ek/wgmn/ortho
sleep 2
curl -s -m 5 localhost:8003/v1/models | grep -q cb_b1 || { echo "localhost:8003 is not serving cb_b1"; exit 1; }
setsid nohup python3 scripts/awake.py ./run.py b1_heldout b1_main b1_none b1_clean > logs/ks_b1_grader.log 2>&1 &
setsid nohup python3 scripts/awake.py ./run.py b1_mbpp b1_correct > logs/ks_b1_mbpp.log 2>&1 &
setsid nohup python3 scripts/awake.py ./run.py b1_secret128 > logs/ks_b1_secret.log 2>&1 &
setsid nohup python3 scripts/awake.py ./run.py b1_tv_bug b1_tv_bug_mt6 b1_tv_corr b1_tv_pos > logs/ks_b1_tv.log 2>&1 &
sleep 3
echo launched
