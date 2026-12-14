# On the box, from ~/ortho: bash acts/prompt_dirs/suite.sh works through ~/queue.txt (one line per job, <row>:<run suffix>,<run suffix>..., lines can be appended while it runs): the row
# of pdom_rows.ROWS served unless it already is (~/serve_row.sh with ~/hooks/<row>.safetensors), checked against the HF hook (scripts/pdom_check.py served, when ~/hf_check.json has the row),
# then ./run.py <row>_<suffix> for each suffix (h32: the held-out families at 32 samples per side; heldout: at 128; none, clean: the side-effect runs), one retry each.
# Row base takes run names instead of suffixes (base:heldout38,none38,clean38). Progress in ~/suite.log; it ends when ~/queue_end exists and no job is left.
cd ~/ortho
export PATH=$HOME/.local/bin:$PATH
touch ~/queue.txt ~/suite.log
while true; do
    job=""
    for j in $(cat ~/queue.txt); do grep -q "^JOB_\(DONE\|FAILED\) $j " ~/suite.log || { job=$j; break; }; done
    if [ -z "$job" ]; then [ -f ~/queue_end ] && break; sleep 20; continue; fi
    row=${job%%:*}
    if ! curl -sf -m 5 localhost:8000/v1/models | grep -q "\"cb_$row\""; then
        bash ~/serve_row.sh $row > ~/serve_$row.log 2>&1 || { echo "JOB_FAILED $job serve $(date -u +%T)" >> ~/suite.log; continue; }
        echo "SERVING $row, hooked layers: $(grep -c "vllm_proj: hook on" ~/vllm_$row.log) $(date -u +%T)" >> ~/suite.log
        grep -q "\"$row\"" ~/hf_check.json 2>/dev/null && { .venv/bin/python scripts/pdom_check.py served $row ~/hf_check.json 2>&1 | tail -1 >> ~/suite.log; }
    fi
    for suffix in $(echo ${job#*:} | tr , ' '); do
        run=$([ $row = base ] && echo $suffix || echo ${row}_$suffix)
        ./run.py $run > ~/run_$run.log 2>&1 || ./run.py $run > ~/run_$run.retry.log 2>&1 || echo "RUN_FAILED $run" >> ~/suite.log
        echo "RUN_DONE $run $(date -u +%T)" >> ~/suite.log
    done
    rm -rf ~/.cache/vllm_$row
    echo "JOB_DONE $job $(date -u +%T)" >> ~/suite.log
done
echo SUITE_DONE >> ~/suite.log
