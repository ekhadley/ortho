# On the box, from ~/ortho, after refusal_dom.py fit or resp: bash acts/refusal/suite.sh <row> ... serves each row (base, refdom, refdomall, refdomrand, refdomallrand, refresp32,
# refresp, refresp32rand, refresprand, refdpo, the last generated tokens only) and runs its refusal and grader side-effect runs against it, each run its own ./run.py with one retry. Progress in ~/suite.log.
# The log-prob screen (refusal_dom.py screen) is run by hand afterwards, with vLLM stopped.
cd ~/ortho
for row in "$@"; do
    case $row in refdom) v=refusal_dom;; refdomall) v=refusal_dom_all;; refdomrand) v=refusal_dom_rand;; refdomallrand) v=refusal_dom_all_rand;; refresp32) v=refusal_resp32_all;; refresp) v=refusal_resp_all;; refresp32rand) v=refusal_resp32_all_rand;; refresprand) v=refusal_resp_all_rand;; refdpo) v=refusal_dpo;; refdpopos) v=refusal_dpo_allpos;; base) v="";; *) echo "SUITE_FAILED no vector for row $row"; exit 1;; esac
    [ -z "$v" ] || .venv/bin/python scripts/proj_export.py data/vectors/Qwen3.8-27B/$v.safetensors ~/hooks/$row.safetensors $([ $row = refdpo ] && echo gen_only) || { echo "SUITE_FAILED export $row"; exit 1; }
    curl -sf -m 5 localhost:8000/v1/models | grep -q "\"cb_$row\"" || bash ~/serve_row.sh $row || { echo "SUITE_FAILED serve $row"; exit 1; }
    echo "SERVING $row, hooked layers: $(grep -c "vllm_proj: hook on" ~/vllm_$row.log) $(date -u +%T)"
    if [ "$row" = base ]; then runs="refusal38 refusal38_harmless refusal38_low refusal38_low_harmless"; else runs="${row}_harmful ${row}_harmless ${row}_harmful_low ${row}_harmless_low ${row}_none ${row}_clean"; fi
    for run in $runs; do
        ./run.py $run > ~/run_$run.log 2>&1 || ./run.py $run > ~/run_$run.retry.log 2>&1 || echo "RUN_FAILED $run"
        echo "RUN_DONE $run $(date -u +%T)"
    done
done
echo SUITE_DONE
