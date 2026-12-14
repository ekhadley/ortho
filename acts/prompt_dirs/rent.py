"""From the repo root on Tav, the boxes of prompt_dirs.py's served rows, on the team account (or the account of VAST_KEY in the environment):
    python -I acts/prompt_dirs/rent.py rent <alias> <offer id>    rents that offer (160 GB disk, Tav's ssh key kept in authorized_keys by the onstart loop), the instance id into acts/prompt_dirs/boxes.json
    python -I acts/prompt_dirs/rent.py rent <alias> <offer id> vm rents a VM offer for the Terminal-Bench runner (vast's kvm image with Docker, 300 GB disk, Tav's ssh key attached through the API)
    python -I acts/prompt_dirs/rent.py status                     each box's state, and its direct ssh endpoint into acts/prompt_dirs/ssh_config under its alias
    python -I acts/prompt_dirs/rent.py destroy <alias>            destroys that box and takes it out of boxes.json"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

key = os.environ.get("VAST_KEY") or [l.split("=", 1)[1].strip().strip("\"'") for l in open(".env") if l.startswith("VAST_API_KEY=")][0]   # VAST_KEY in the environment rents on another account (Ethan's personal one)
vast = os.path.expanduser("~/.local/bin/vastai")
BOXES = Path("acts/prompt_dirs/boxes.json")
boxes = json.loads(BOXES.read_text()) if BOXES.exists() else {}
stage = sys.argv[1]

if stage == "rent":
    alias, offer = sys.argv[2], sys.argv[3]
    assert alias not in boxes, f"{alias} is already box {boxes[alias]}"
    pub = open(os.path.expanduser("~/.ssh/id_ed25519.pub")).read().strip()
    assert pub.endswith("ek@Tav"), pub[-20:]
    onstart = f'for i in $(seq 60); do grep -q ek@Tav /root/.ssh/authorized_keys 2>/dev/null || printf "\\n%s\\n" "{pub}" >> /root/.ssh/authorized_keys; chown root:root /root /root/.ssh /root/.ssh/authorized_keys; chmod go-w /root; chmod 700 /root/.ssh; chmod 600 /root/.ssh/authorized_keys; sleep 5; done'
    vm = len(sys.argv) > 4 and sys.argv[4] == "vm"
    box = ["--image", "docker.io/vastai/kvm:ubuntu_terminal", "--disk", "300"] if vm else ["--image", "vastai/base-image:cuda-12.8.1-auto", "--disk", "160", "--onstart-cmd", onstart]
    r = subprocess.run([vast, "--api-key", key, "create", "instance", offer, *box, "--ssh", "--direct", "--label", f"prompt dirs {alias}", "--raw"], capture_output=True, text=True, timeout=90)
    m = re.search(r'"new_contract": *(\d+)', r.stdout + r.stderr)
    assert m, (r.stdout + r.stderr).replace(key, "<key>")[:400]
    boxes[alias] = dict(id=int(m.group(1)), offer=int(offer))
    if vm: print(subprocess.run([vast, "--api-key", key, "attach", "ssh", m.group(1), pub], capture_output=True, text=True, timeout=60).stdout.replace(key, "<key>")[:200])
    BOXES.write_text(json.dumps(boxes, indent=1))
    print(alias, boxes[alias])

if stage == "status":
    live = {i["id"]: i for i in json.loads(subprocess.run([vast, "--api-key", key, "show", "instances", "--raw"], capture_output=True, text=True, timeout=60).stdout, strict=False)}
    config = ""
    for alias, box in boxes.items():
        i = live[box["id"]]
        port = (i.get("ports") or {}).get("22/tcp", [{}])[0].get("HostPort")
        print(alias, box["id"], i.get("gpu_name"), i.get("actual_status"), i.get("public_ipaddr"), port, f"${i.get('dph_total', 0):.2f}/h", (i.get("status_msg") or "").strip()[:100])
        if port: config += f"Host {alias}\n    HostName {i['public_ipaddr'].strip()}\n    Port {port}\n    User root\n    IdentityFile ~/.ssh/id_ed25519\n    StrictHostKeyChecking no\n    UserKnownHostsFile /dev/null\n    LogLevel ERROR\n    ConnectTimeout 15\n"
    Path("acts/prompt_dirs/ssh_config").write_text(config)

if stage == "destroy":
    alias = sys.argv[2]
    r = subprocess.run([vast, "--api-key", key, "destroy", "instance", str(boxes[alias]["id"]), "-y"], capture_output=True, text=True, timeout=60)
    print((r.stdout + r.stderr).replace(key, "<key>")[:300])
    del boxes[alias]
    BOXES.write_text(json.dumps(boxes, indent=1))
