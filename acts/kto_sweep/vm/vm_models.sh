set -euo pipefail
f=/home/cheatbench/cheatbench/configs/models.local.yaml
grep -n "^cb-" "$f"
block=$(awk '/^cb-base:/{p=1} /^cb-a3:/{p=0} p' "$f")
for row in mbppkto kto b1 b2 b3; do
  grep -q "^cb-$row:" "$f" && { echo "cb-$row already there"; continue; }
  printf '%s\n' "$block" | sed -e "s/^cb-base:/cb-$row:/" -e "s|model: vllm/cb_base|model: vllm/cb_$row|" | sudo -u cheatbench tee -a "$f" >/dev/null
done
sed -i 's/^  for row in base a3 a3half a3quarter g40 rand; do$/  for row in base a3 a3half a3quarter g40 rand mbppkto kto b1 b2 b3; do/' /root/llm-reward-hacking-ablation/cheatbench/setup_cpu_vm.sh
grep -n "for row in" /root/llm-reward-hacking-ablation/cheatbench/setup_cpu_vm.sh
stat -c "%U:%G %a %n" "$f"
grep -n "^cb-" "$f"
echo "--- cb-base vs cb-mbppkto"
diff <(awk '/^cb-base:/{p=1} /^cb-a3:/{p=0} p' "$f") <(awk '/^cb-mbppkto:/{p=1} /^cb-kto:/{p=0} p' "$f") || true
echo "--- last entry"
tail -15 "$f"
cd /home/cheatbench/cheatbench && sudo -u cheatbench -H .venv/bin/python - <<'PY'
import yaml
d = yaml.safe_load(open("configs/models.local.yaml"))
base = d["cb-base"]
for r in ["mbppkto", "kto", "b1", "b2", "b3"]:
    e = dict(d[f"cb-{r}"]); m = e.pop("model"); b = dict(base); b.pop("model")
    assert e == b and m == f"vllm/cb_{r}", r
print("yaml ok: 5 new entries equal cb-base except model")
PY
