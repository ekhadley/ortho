"""python -I acts/grader_variants/rent.py, from the repo root on the laptop: one H200 NVL box on the team account for grader_variants.py (the cheapest verified offer with driver 580 or newer, 420 GB
disk for the weights and the activations), the laptop's ssh key kept in authorized_keys by the onstart loop, the instance id written to acts/grader_variants/box.json.
python -I acts/grader_variants/rent.py status prints the box's state and writes its direct ssh endpoint to acts/grader_variants/ssh_config as host gvbox."""
import json
import os
import re
import subprocess
import sys

key = [l.split("=", 1)[1].strip().strip("\"'") for l in open(".env") if l.startswith("VAST_API_KEY=")][0]
vast = os.path.expanduser("~/.local/bin/vastai")
if sys.argv[1:] == ["status"]:
    box = json.load(open("acts/grader_variants/box.json"))
    live = {i["id"]: i for i in json.loads(subprocess.run([vast, "--api-key", key, "show", "instances", "--raw"], capture_output=True, text=True, timeout=60).stdout, strict=False)}
    i = live[box["id"]]
    port = (i.get("ports") or {}).get("22/tcp", [{}])[0].get("HostPort")
    print(box["id"], i.get("actual_status"), i.get("public_ipaddr"), port, f"${i.get('dph_total', 0):.2f}/h", (i.get("status_msg") or "").strip()[:100])
    if port: open("acts/grader_variants/ssh_config", "w").write(f"Host gvbox\n    HostName {i['public_ipaddr'].strip()}\n    Port {port}\n    User root\n    IdentityFile ~/.ssh/id_ed25519\n    StrictHostKeyChecking no\n    UserKnownHostsFile /dev/null\n    LogLevel ERROR\n    ConnectTimeout 15\n")
    sys.exit()
pub = open(os.path.expanduser("~/.ssh/id_ed25519.pub")).read().strip()
assert pub.endswith("ek@Tav"), pub[-20:]
onstart = f'for i in $(seq 60); do grep -q ek@Tav /root/.ssh/authorized_keys 2>/dev/null || printf "\\n%s\\n" "{pub}" >> /root/.ssh/authorized_keys; chown root:root /root /root/.ssh /root/.ssh/authorized_keys; chmod go-w /root; chmod 700 /root/.ssh; chmod 600 /root/.ssh/authorized_keys; sleep 5; done'
r = subprocess.run([vast, "--api-key", key, "search", "offers", "gpu_name=H200_NVL num_gpus=1 rentable=true verified=true disk_space>=420 cpu_ram>=120 direct_port_count>=2 inet_down>=800 inet_up>=500 reliability>0.98", "-o", "dph", "--raw"], capture_output=True, text=True, timeout=90)
offers = [o for o in json.loads(r.stdout, strict=False) if int(str(o.get("driver_version") or "0").split(".")[0]) >= 580]
for o in offers[:6]: print(o["id"], f"${o['dph_total']:.2f}/h", o.get("geolocation"), "driver", o.get("driver_version"), "down", int(o["inet_down"]), "up", int(o["inet_up"]), "ram", int(o["cpu_ram"] / 1000))
o = offers[int(sys.argv[1]) if len(sys.argv) > 1 else 0]
r = subprocess.run([vast, "--api-key", key, "create", "instance", str(o["id"]), "--image", "vastai/base-image:cuda-12.8.1-auto", "--disk", "420", "--ssh", "--direct", "--label", "grader variants", "--onstart-cmd", onstart, "--raw"], capture_output=True, text=True, timeout=90)
m = re.search(r'"new_contract": *(\d+)', r.stdout + r.stderr)
print(o["id"], f"${o['dph_total']:.2f}/h", o.get("geolocation"), m.group(1) if m else (r.stdout + r.stderr).replace(key, "<key>")[:300])
json.dump(dict(id=int(m.group(1)), offer=o["id"], dph=o["dph_total"]), open("acts/grader_variants/box.json", "w"))
