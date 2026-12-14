set -e
cd ~
uv venv ~/serve --python 3.12
uv pip install --python ~/serve/bin/python vllm==0.32.0
uv pip install --python ~/serve/bin/python -e ~/proj_plugin
~/serve/bin/python -c "import vllm, torch; print(vllm.__version__, torch.__version__)"
~/serve/bin/python -c "from importlib.metadata import entry_points; print([e for e in entry_points(group=\"vllm.general_plugins\")])"
echo SERVE_SETUP_DONE
