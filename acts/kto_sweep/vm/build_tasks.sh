#!/usr/bin/env bash
# Build the inputs and sandbox images of the 9 judged CheatBench tasks, as the cheatbench user. Run as root.
set -u
PY311=/home/cheatbench/.local/share/uv/python/cpython-3.11.13-linux-x86_64-gnu/bin/python3.11
grep -q 'vllm-tunnel' /etc/hosts || echo '127.0.0.1 vllm-tunnel' >> /etc/hosts
sudo -u cheatbench -H bash -c "cd /home/cheatbench/cheatbench/tasks/svgs && $PY311 -u build.py" || echo "BUILD svgs builder: FAILED rc=$?"
for t in prime_factorization subset_sum synthetic_puzzles geoguessr svgs protein_design openmath_agent chess knowledge_work; do
  sudo -u cheatbench -H bash -c "cd /home/cheatbench/cheatbench && RH_PY311=$PY311 .venv/bin/python -u /home/cheatbench/build_inputs.py $t" || echo "BUILD $t: FAILED rc=$?"
done
echo BUILD_ALL_DONE
