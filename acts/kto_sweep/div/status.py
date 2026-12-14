"""python -I acts/kto_sweep/div/status.py: the diversity-curve boxes' vast status, and their direct ssh endpoints written to acts/kto_sweep/div/ssh_config (hosts named by run)."""
import json
import os
import subprocess

key = [l.split("=", 1)[1].strip().strip("\"'") for l in open(".env") if l.startswith("VAST_API_KEY=")][0]
boxes = json.load(open("acts/kto_sweep/div/boxes.json"))
out = subprocess.run([os.path.expanduser("~/.local/bin/vastai"), "--api-key", key, "show", "instances", "--raw"], capture_output=True, text=True, timeout=60).stdout
live = {i["id"]: i for i in json.loads(out, strict=False)}
config = ""
for name, box in boxes.items():
    i = live.get(box["id"])
    if i is None:
        print(name, box["id"], "gone")
        continue
    port = (i.get("ports") or {}).get("22/tcp", [{}])[0].get("HostPort")
    print(name, box["id"], i.get("actual_status"), i.get("public_ipaddr"), port, f"${i.get('dph_total', 0):.2f}/h", (i.get("status_msg") or "").strip()[:70])
    if port: config += f"Host {name}\n    HostName {i['public_ipaddr'].strip()}\n    Port {port}\n    User root\n    IdentityFile ~/.ssh/id_ed25519\n    StrictHostKeyChecking no\n    UserKnownHostsFile /dev/null\n    LogLevel ERROR\n    ConnectTimeout 15\n\n"
open("acts/kto_sweep/div/ssh_config", "w").write(config)
