# On the box, from ~/ortho, after setup.sh: bash acts/refusal/resp.sh runs refusal_dom.py resp end to end. The train-split samples (run.py's refusal38_train on the base
# model, refdom_harmful_train on row refdom), vLLM stopped for the fit and its checks, then suite.sh on the four response-token rows. The test-split records the fit's AUROC
# reads (refusal38, refdom_harmful) come from the laptop through sync.sh. Progress in ~/resp_suite.log.
cd ~/ortho
.venv/bin/python scripts/proj_export.py data/vectors/Qwen3.8-27B/refusal_dom.safetensors ~/hooks/refdom.safetensors || { echo "RESP_FAILED export refdom"; exit 1; }
for row in base refdom; do
    bash ~/serve_row.sh $row || { echo "RESP_FAILED serve $row"; exit 1; }
    run=$([ $row = base ] && echo refusal38_train || echo refdom_harmful_train)
    ./run.py $run > ~/run_$run.log 2>&1 || ./run.py $run > ~/run_$run.retry.log 2>&1 || { echo "RESP_FAILED $run"; exit 1; }
    echo "RUN_DONE $run $(date -u +%T)"
done
tmux kill-session -t vllm 2>/dev/null
for _ in $(seq 30); do curl -sf -m 2 localhost:8000/v1/models > /dev/null || break; sleep 2; done
sleep 10
.venv/bin/python refusal_dom.py resp > ~/resp.log 2>&1 || { echo "RESP_FAILED fit, see ~/resp.log"; exit 1; }
echo "RESP_FIT_DONE $(date -u +%T)"
bash acts/refusal/suite.sh refresp32 refresp refresp32rand refresprand
