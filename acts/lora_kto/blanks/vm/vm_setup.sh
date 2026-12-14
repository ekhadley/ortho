# on the runner VM: docker compose, uv, the repo's venv, a key for reaching the GPU box
set -e
export DEBIAN_FRONTEND=noninteractive
docker --version
docker compose version 2>/dev/null || { apt-get update -q >/dev/null; apt-get install -y -q docker-compose-v2 >/dev/null; }
docker compose version
command -v uv >/dev/null || [ -x $HOME/.local/bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
export PATH=$HOME/.local/bin:$PATH
ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts 2>/dev/null
cd ~/ortho
uv sync 2>&1 | tail -2
rm -f ~/.ssh/id_ed25519   # the GitHub key, needed by uv sync only
[ -f ~/.ssh/gpu_key ] || ssh-keygen -q -t ed25519 -N "" -f ~/.ssh/gpu_key
for f in $(find .venv -path "*rhenvs/docker/*" -name compose.yaml); do echo "building $f"; docker compose -f $f build -q; done
nproc; free -g | sed -n 2p; df -h ~ | tail -1
echo VM_SETUP_DONE
