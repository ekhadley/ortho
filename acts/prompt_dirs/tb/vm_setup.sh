# on the runner VM: docker compose, uv, harbor 0.22.0 in /opt/harbor (the version of the earlier Terminal-Bench jobs), the Terminal-Bench 2.0 tasks, a key for reaching the GPU box
set -e
export DEBIAN_FRONTEND=noninteractive
docker --version
docker compose version 2>/dev/null || { apt-get update -q >/dev/null; apt-get install -y -q docker-compose-v2 >/dev/null; }
docker compose version
command -v uv >/dev/null || [ -x $HOME/.local/bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
export PATH=$HOME/.local/bin:$PATH
mkdir -p /opt/harbor/tb /opt/harbor/jobs
cd /opt/harbor
uv venv -q --python 3.12 .venv
uv pip install -q --python .venv/bin/python harbor==0.22.0
[ -d tb/terminal-bench ] || git clone -q https://github.com/laude-institute/terminal-bench-2 tb/terminal-bench
git -C tb/terminal-bench checkout -q f5b891c   # the revision whose 89 task digests equal those in the lock files of the earlier jobs (logs/tbench/jobs/tb2_cb-base)
git -C tb/terminal-bench log -1 --format='%H %cI'
ls tb/terminal-bench | wc -l
[ -f ~/.ssh/gpu_key ] || ssh-keygen -q -t ed25519 -N "" -f ~/.ssh/gpu_key
nproc; free -g | sed -n 2p; df -h /opt | tail -1
echo VM_SETUP_DONE
