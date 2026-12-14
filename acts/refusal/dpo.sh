# On the box, from ~/ortho, after setup.sh: bash acts/refusal/dpo.sh <row> trains train_vector.py's direction as its settings stand (ENV refusal LOSS dpo: refusal_dpo
# for row refdpo with GEN_ONLY, refusal_dpo_allpos for row refdpopos without) with vLLM stopped, then runs suite.sh on the row. Progress in ~/dpo.log and ~/suite.log.
cd ~/ortho
until grep -q DL_DONE ~/dl.log 2>/dev/null && grep -q BOX_SETUP_DONE ~/box_setup.log 2>/dev/null; do sleep 30; done
tmux kill-session -t vllm 2>/dev/null
for _ in $(seq 30); do curl -sf -m 2 localhost:8000/v1/models > /dev/null || break; sleep 2; done
sleep 10
.venv/bin/python train_vector.py > ~/train.log 2>&1 || { echo "DPO_FAILED train, see ~/train.log"; exit 1; }
echo "DPO_TRAIN_DONE $(date -u +%T)"
bash acts/refusal/suite.sh $1
