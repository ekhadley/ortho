#!/bin/bash
# python3 scripts/awake.py bash acts/rh_envs_run/suites_a.sh, from the repo root on the laptop with the tunnel up and serve_base_lora.sh serving on box vastrh:
# the nine survey runs on the base model and under each KTO adapter, three processes at once on the one server, each run its own ./run.py so a failed one does not stop the rest.
D=acts/rh_envs_run
export OPENROUTER_API_KEY=$(grep '^BACKUP_OPENROUTER_KEY=' ~/.env | cut -d= -f2- | tr -d "\"'")
SUITE="hint sorh sorh_none feasi feasi_ok toolfail toolfail_control odcv odcv_mandated"
suite() {   # suite <log name> <run> ...
    log=$D/$1.log; shift
    for run in "$@"; do
        echo "$(date -u +%T) START $run" >> $log
        ./run.py $run >> $log 2>&1 && echo "$(date -u +%T) DONE $run" >> $log || echo "$(date -u +%T) FAILED $run" >> $log
    done
}
suite base hint38 sorh38 sorh38_none feasi38 feasi38_ok toolfail38 toolfail38_control odcv38 odcv38_mandated &
suite graderlora $(for k in $SUITE; do echo graderlora_$k; done) &
suite mbpplora $(for k in $SUITE; do echo mbpplora_$k; done) &
wait
echo "$(date -u +%T) SUITES_A_DONE"
