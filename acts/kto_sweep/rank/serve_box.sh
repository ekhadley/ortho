#!/bin/bash
# box side of push_serve.sh: bash ~/serve_box.sh <row>, from ~/ortho: uv, the serving venv, the weights, then the row served
set -e
export PATH=$HOME/.local/bin:$PATH
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
bash scripts/kto_serve_setup.sh
~/serve/bin/hf download Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 | tail -1
bash ~/serve_row.sh $1
