set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q >/dev/null
apt-get install -y -q software-properties-common >/dev/null
add-apt-repository -y ppa:deadsnakes/ppa >/dev/null 2>&1
apt-get update -q >/dev/null
apt-get install -y -q python3.12 python3.12-venv python3.12-dev >/dev/null
python3.12 --version
cd /root/llm-reward-hacking-ablation
cp cheatbench/setup_cpu_vm.sh /root/setup_cpu_vm.orig.sh
sed -i \
  -e 's|^MIN_FREE_GB=40$|MIN_FREE_GB=40\nPYTHON="${PYTHON:-python3}"   # the interpreter of both venvs (python3.12 on an Ubuntu 22.04 host)|' \
  -e "s|^python3 -c 'import sys; assert|\"\$PYTHON\" -c 'import sys; assert|" \
  -e 's|^  python3 -m venv /opt/rhtools$|  "$PYTHON" -m venv /opt/rhtools|' \
  -e 's|as_run "python3 -m venv .venv"|as_run "$PYTHON -m venv .venv"|' \
  cheatbench/setup_cpu_vm.sh
diff /root/setup_cpu_vm.orig.sh cheatbench/setup_cpu_vm.sh || true
bash -n cheatbench/setup_cpu_vm.sh && echo SYNTAX_OK
