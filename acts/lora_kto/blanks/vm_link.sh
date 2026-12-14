# bash acts/lora_kto/blanks/vm_link.sh, on the laptop: authorizes the runner VM's key on the GPU box, checks the VM reaches it and that the launcher imports on the VM
set -e
S="/usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=15"
$S vastblanksvm 'cat ~/.ssh/gpu_key.pub' < /dev/null | $S vastblanks 'k=$(cat); grep -qF "$k" ~/.ssh/authorized_keys || printf "\n%s\n" "$k" >> ~/.ssh/authorized_keys; echo 4 > /root/.watchdog_hours; stat -c "%U %a" /root /root/.ssh; cat /root/watchdog.status'
$S vastblanksvm 'ssh -i ~/.ssh/gpu_key -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15 -p 61814 root@38.20.137.72 "hostname; curl -s -m 5 localhost:8000/v1/models | head -c 120"; echo; cd ~/ortho && ./run.py 2>&1 | grep -c kto_; ./run.py 2>&1 | grep -E "kto_(main|heldout|secret|correct) " | cut -c1-200' < /dev/null
