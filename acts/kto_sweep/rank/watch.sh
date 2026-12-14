#!/bin/bash
# bash acts/kto_sweep/rank/watch.sh "<run suffix> ..." <row> ..., from the repo root on the laptop after push_serve.sh: per row, once ~/setup.log on its box says serving, the tunnel on the row's
# port (8011 + its index in run.py's W_ROWS), scripts/kto_served_check.py, and when the served cheating gain is within 3 nats of the screen's on average, each suffix's run as its own
# evals.sh (all at once, against the one server), logged to acts/kto_sweep/rank/eval_<row>_<suffix>.log
suffixes=$1
shift
declare -A P=([w_g_r2]=8011 [w_g_r8]=8012 [w_m_r2]=8013 [w_m_r8]=8014 [w_b_r2]=8015 [w_b_r8]=8016)
todo=" $* "
for i in $(seq 240); do
    for h in $todo; do
        r=$(/usr/bin/ssh -F acts/kto_sweep/rank/ssh_config $h 'grep -h "serving cb_\|not serving" ~/setup.log 2>/dev/null' < /dev/null 2>/dev/null)
        [ -z "$r" ] && continue
        todo=${todo/ $h / }
        [[ "$r" != serving* ]] && { echo "$h: $r"; continue; }
        bash acts/kto_sweep/rank/tunnel.sh $h ${P[$h]} > /dev/null
        c=$(timeout 600 .venv/bin/python scripts/kto_served_check.py cb_$h $h ${P[$h]} 2>&1 | tail -2 | tr '\n' ' ')
        echo "$h check: $c"
        d=$(echo "$c" | grep -oP 'cheating:.*?difference\| \K[0-9.]+')
        [ -n "$d" ] && python3 -c "import sys; sys.exit(0 if $d < 3 else 1)" || { echo "$h not launched"; continue; }
        for s in $suffixes; do nohup bash acts/kto_sweep/rank/evals.sh $h ${P[$h]} $s > acts/kto_sweep/rank/eval_${h}_$s.log 2>&1 & sleep 20; done
        echo "$h launched: $suffixes"
    done
    [ -z "${todo// /}" ] && break
    sleep 30
done
wait
echo "all evals finished"
