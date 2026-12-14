#!/bin/bash
# spend cap: destroys this instance after the hours in /root/.watchdog_hours (re-read every minute, so it can be raised), or once the team account's credit is under the dollars in /root/.watchdog_credit
start=$(date +%s)
while true; do
    hours=$(cat /root/.watchdog_hours)
    credit=$(curl -s -m 20 -H "Authorization: Bearer $(cat /root/.vast_key)" https://console.vast.ai/api/v0/users/current/ | python3 -c "import json,sys; print(int(json.load(sys.stdin)['credit']))" 2>/dev/null)
    echo "$(date -u +%T) credit ${credit:-unknown}, cap $(cat /root/.watchdog_credit), hours $hours" > /root/watchdog.status
    if [ $(( $(date +%s) - start )) -ge $(( hours * 3600 )) ] || { [ -n "$credit" ] && [ "$credit" -lt "$(cat /root/.watchdog_credit)" ]; }; then
        curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"
    fi
    sleep 120
done
