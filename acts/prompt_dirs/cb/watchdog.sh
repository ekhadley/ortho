#!/bin/bash
# On the GPU box, in tmux: the spend cap of the CheatBench run. After the hours in /root/.watchdog_hours (re-read every pass, so it can be raised), or once the team account's credit is
# under the dollars in /root/.watchdog_credit, it destroys the CheatBench VM (/root/.vast_vm_id; the VM holds no vast key) and then this instance (/root/.vast_id).
start=$(date +%s)
while true; do
    hours=$(cat /root/.watchdog_hours)
    credit=$(curl -s -m 20 -H "Authorization: Bearer $(cat /root/.vast_key)" https://console.vast.ai/api/v0/users/current/ | python3 -c "import json,sys; print(int(json.load(sys.stdin)['credit']))" 2>/dev/null)
    echo "$(date -u +%T) credit ${credit:-unknown}, cap $(cat /root/.watchdog_credit), hours $hours" > /root/watchdog.status
    if [ $(( $(date +%s) - start )) -ge $(( hours * 3600 )) ] || { [ -n "$credit" ] && [ "$credit" -lt "$(cat /root/.watchdog_credit)" ]; }; then
        curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_vm_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"
        curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"
    fi
    sleep 120
done
