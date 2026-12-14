# On the box, when PyPI is slow per connection: bash ~/ortho/acts/screen_check/fast_setup.sh. The wheels over 8 MB of both venvs come through aria2c on 16 connections each into ~/wheels, then the installs
# read them with --find-links: the serving venv (scripts/kto_serve_setup.sh's steps) and the repo's .venv from uv.lock (run it as .venv/bin/python, never uv run). The weights download alongside.
set -e
cd ~/ortho
set -a; . ./.env; set +a
export UV_HTTP_TIMEOUT=900
(uv tool run --from huggingface_hub hf download Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 > ~/dl.log 2>&1; echo DL_DONE >> ~/dl.log) &
apt-get install -y aria2 > /dev/null 2>&1
mkdir -p ~/wheels ~/proj_plugin ~/hooks
[ -d ~/serve ] || uv venv ~/serve --python 3.12
uv pip install --python ~/serve/bin/python --dry-run vllm==0.32.0 2>&1 | grep '^ + ' | sed 's/^ + //' > ~/plan_serve.txt
uv export --frozen --no-hashes --no-emit-project > ~/req_ortho.txt 2> /dev/null
python3 - <<'PY'
import json, re, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
home = Path.home()
want = [(l.split("==")[0], l.split("==")[1].strip(), "cp312") for l in (home / "plan_serve.txt").read_text().splitlines() if "==" in l]
want += [(m.group(1), m.group(2), "cp313") for l in (home / "req_ortho.txt").read_text().splitlines() if (m := re.match(r"^([A-Za-z0-9_.\-]+)==([^ ;\\]+)", l))]
def urls(item):
    name, version, py = item
    try: files = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=60))["urls"]
    except Exception as e: return []
    ok = [f for f in files if f["packagetype"] == "bdist_wheel" and f["size"] > 8e6 and "musllinux" not in f["filename"] and any(tag in f["filename"] for tag in (py + "-", "abi3", "py3-none", "py2.py3-none")) and ("x86_64" in f["filename"] or "-any" in f["filename"])]
    return [f["url"] for f in ok[:1]]
with ThreadPoolExecutor(16) as ex: found = sorted({u for us in ex.map(urls, sorted(set(want))) for u in us})
(home / "urls.txt").write_text("\n".join(found) + "\n")
print(f"{len(found)} wheels over 8 MB for {len(set(want))} pins")
PY
aria2c -q -c -x 16 -s 16 -j 8 -d ~/wheels -i ~/urls.txt || true
ls ~/wheels | wc -l; du -sh ~/wheels
cp scripts/vllm_proj.py ~/proj_plugin/vllm_proj.py
cp scripts/kto_serve_row.sh ~/serve_row.sh
sed -n '/^cat > ~\/proj_plugin\/pyproject.toml/,/^TOML$/p' scripts/kto_serve_setup.sh | bash
uv pip install --python ~/serve/bin/python --find-links ~/wheels vllm==0.32.0
uv pip install --python ~/serve/bin/python -e ~/proj_plugin
~/serve/bin/python -c "import vllm, torch; print(vllm.__version__, torch.__version__)"
echo SERVE_SETUP_DONE
uv venv .venv --python 3.13
uv pip install --python .venv/bin/python --no-deps --find-links ~/wheels -r ~/req_ortho.txt   # the export is the whole pinned set, and resolving it again trips on two git URLs of one package
.venv/bin/python -c "import torch, transformers, mechtools; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
wait
echo BOX_SETUP_DONE
