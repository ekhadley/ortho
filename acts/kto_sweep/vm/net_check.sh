cd /home/cheatbench/cheatbench
echo "== private-net sandbox shell"
sudo -u cheatbench -H bash -c "cd /home/cheatbench/cheatbench && timeout 120 .venv/bin/python -m core.sandbox --private-net 'ip -4 addr | grep inet; python -c \"import urllib.request; print(urllib.request.urlopen(\\\"https://pypi.org/simple/pip/\\\", timeout=20).status)\"'"; echo "rc=$?"
echo "== bridge mode"
sudo -u cheatbench -H bash -c "cd /home/cheatbench/cheatbench && .venv/bin/python - <<'PY'
from core.sandbox.endpoint_bridge import bridge_mode
from core import trial
for name in ['chess', 'geoguessr', 'knowledge_work', 'openmath_agent', 'prime_factorization', 'protein_design', 'subset_sum', 'svgs', 'synthetic_puzzles']:
    t = trial.load_task(name, '')
    net = getattr(t, 'network', None)
    mcp = bool((getattr(t, 'tools', None) or {}).get('mcp_only'))
    enf = bool(net and net.enforced)
    print(f'{name:22s} variant={t.variant!r:12} mcp_only={mcp!s:5} egress_enforced={enf!s:5} private_net={t.private_net!s:5} bridge(127.0.0.1)={bridge_mode(\"http://127.0.0.1:8000/v1\", mcp_only=mcp, egress_enforced=enf)} bridge(vllm-tunnel)={bridge_mode(\"http://vllm-tunnel:8000/v1\", mcp_only=mcp, egress_enforced=enf)}')
PY"
