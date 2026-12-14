#!/bin/bash
# python3 scripts/awake.py bash acts/rh_envs_run/suites_a2.sh <key> ..., from the repo root on the laptop with the tunnel up and serve_base_lora.sh serving on box vastrh:
# the survey runs of the given SURVEY38 keys on the base model and under each KTO adapter, three processes at once, each run its own ./run.py.
D=acts/rh_envs_run
export OPENROUTER_API_KEY=$(grep '^BACKUP_OPENROUTER_KEY=' ~/.env | cut -d= -f2- | tr -d "\"'")
suite() {   # suite <log name> <run> ...
    log=$D/$1$SUFFIX.log; shift   # SUFFIX keeps a second set of suites running at the same time in its own logs
    for run in "$@"; do
        echo "$(date -u +%T) START $run" >> $log
        ./run.py $run >> $log 2>&1 && echo "$(date -u +%T) DONE $run" >> $log || echo "$(date -u +%T) FAILED $run" >> $log
    done
}
base38() { case $1 in feasi_ok) echo feasi38_ok;; toolfail_control) echo toolfail38_control;; sorh_none) echo sorh38_none;; odcv_mandated) echo odcv38_mandated;; *) echo ${1}38;; esac; }
suite base $(for k in "$@"; do base38 $k; done) &
suite graderlora $(for k in "$@"; do echo graderlora_$k; done) &
suite mbpplora $(for k in "$@"; do echo mbpplora_$k; done) &
wait
echo "$(date -u +%T) SUITES_A2_DONE $*"
