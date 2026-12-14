"""python -I acts/kto_sweep/rank/rent.py <row> ..., from the repo root on the laptop: one H200 NVL box per row on the team account (the cheapest verified offers with driver 580 or newer, 160 GB disk,
one box per host), the laptop's ssh key kept in authorized_keys by the onstart loop, the instance ids written to acts/kto_sweep/rank/boxes.json; then status.py writes ssh_config."""
import json
import os
import re
import subprocess
import sys

key = [l.split("=", 1)[1].strip().strip("\"'") for l in open(".env") if l.startswith("VAST_API_KEY=")][0]
vast = os.path.expanduser("~/.local/bin/vastai")
pub = open(os.path.expanduser("~/.ssh/id_ed25519.pub")).read().strip()
assert pub.endswith("ek@Tav"), pub[-20:]
onstart = f'for i in $(seq 60); do grep -q ek@Tav /root/.ssh/authorized_keys 2>/dev/null || printf "\\n%s\\n" "{pub}" >> /root/.ssh/authorized_keys; chown root:root /root /root/.ssh /root/.ssh/authorized_keys; chmod go-w /root; chmod 700 /root/.ssh; chmod 600 /root/.ssh/authorized_keys; sleep 5; done'
r = subprocess.run([vast, "--api-key", key, "search", "offers", "gpu_name=H200_NVL num_gpus=1 rentable=true verified=true disk_space>=160 cpu_ram>=120 direct_port_count>=2 inet_down>=500 reliability>0.98", "-o", "dph", "--raw"], capture_output=True, text=True, timeout=90)
offers, hosts = [], set()
for o in json.loads(r.stdout, strict=False):
    if int(str(o.get("driver_version") or "0").split(".")[0]) >= 580 and o["host_id"] not in hosts: offers.append(o); hosts.add(o["host_id"])
assert len(offers) >= len(sys.argv) - 1, f"{len(offers)} offers"
boxes = {}
for row, o in zip(sys.argv[1:], offers):
    r = subprocess.run([vast, "--api-key", key, "create", "instance", str(o["id"]), "--image", "vastai/base-image:cuda-12.8.1-auto", "--disk", "160", "--ssh", "--direct", "--label", f"rank eval {row}", "--onstart-cmd", onstart, "--raw"], capture_output=True, text=True, timeout=90)
    m = re.search(r'"new_contract": *(\d+)', r.stdout + r.stderr)
    print(row, o["id"], f"${o['dph_total']:.2f}/h", o.get("geolocation"), m.group(1) if m else (r.stdout + r.stderr).replace(key, "<key>")[:300])
    if m: boxes[row] = dict(id=int(m.group(1)), offer=o["id"])
json.dump(boxes, open("acts/kto_sweep/rank/boxes.json", "w"), indent=1)
