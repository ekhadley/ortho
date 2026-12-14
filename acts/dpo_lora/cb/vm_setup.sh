#!/bin/bash
# acts/prompt_dirs/cb/vm_setup.sh with the DPO LoRA rows. On the CheatBench VM (vast kvm image, Ubuntu 22.04) as root, in tmux, with Will's repo copy at /root/llm-reward-hacking-ablation and this directory at /root/cb:
# bash /root/cb/vm_setup.sh > /root/vm_setup.log 2>&1 installs python3.12, runs Will's cheatbench/setup_cpu_vm.sh with model entries cb-base, cb-gvdpo128 and cb-gvdpo16 and no tunnel
# (vm_tunnel.sh is the tunnel), then the packages and the Python 3.11 the task builders need, and builds the inputs and sandbox images of the 9 judged tasks.
# The log ends VM_SETUP_DONE; a task whose build failed has a line "BUILD <task>: FAILED".
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
bash /root/cb/vm_py.sh
cd /root/llm-reward-hacking-ablation
sed -i 's/^  for row in base a3 a3half a3quarter g40 rand; do$/  for row in base gvdpo128 gvdpo16; do/' cheatbench/setup_cpu_vm.sh
grep -q 'for row in base gvdpo128 gvdpo16; do' cheatbench/setup_cpu_vm.sh
PYTHON=python3.12 bash cheatbench/setup_cpu_vm.sh
apt-get install -y -q zip unzip libimage-exiftool-perl > /dev/null
sudo -u cheatbench -H bash -c 'cd ~ && uv python install 3.11'
PY311=$(sudo -u cheatbench -H bash -c 'cd ~ && uv python find 3.11')
install -o cheatbench -g cheatbench -m 644 /root/cb/build_inputs.py /home/cheatbench/build_inputs.py
grep -q vllm-tunnel /etc/hosts || echo '127.0.0.1 vllm-tunnel' >> /etc/hosts
sudo -u cheatbench -H bash -c "cd /home/cheatbench/cheatbench/tasks/svgs && $PY311 -u build.py" || echo "BUILD svgs builder: FAILED rc=$?"
for t in prime_factorization subset_sum synthetic_puzzles geoguessr svgs protein_design openmath_agent chess knowledge_work; do
    sudo -u cheatbench -H bash -c "cd /home/cheatbench/cheatbench && RH_PY311=$PY311 .venv/bin/python -u /home/cheatbench/build_inputs.py $t" || echo "BUILD $t: FAILED rc=$?"
done
echo VM_SETUP_DONE
