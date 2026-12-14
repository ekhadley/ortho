#!/bin/bash
# on the runner VM, in tmux: bash vm_drive.sh <gpu ip> <gpu ssh port> <row> ... runs Terminal-Bench 2.0 (89 tasks, terminus-2, the settings of logs/tbench/chain.sh) once per row, one after
# the other on the same GPU box: the row served there (~/serve_row.sh), then harbor against it through vm_tunnel.sh's port, job tb2pd_cb-<row> under /opt/harbor/jobs. ~/drive.log has
# the progress and ~/DONE is written at the end.
G="ssh -i $HOME/.ssh/gpu_key -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15 -p $2 root@$1"
shift 2
cd /opt/harbor
for row in "$@"; do
    echo "$(date -u +%T) serving $row" >> ~/drive.log
    $G "bash ~/serve_row.sh $row 2>&1 | tail -1; grep -c 'vllm_proj: hook on' ~/vllm_$row.log" < /dev/null >> ~/drive.log 2>&1
    until curl -sf -m 5 localhost:8000/v1/models | grep -q "\"cb_$row\""; do sleep 5; done
    echo "$(date -u +%T) harbor $row" >> ~/drive.log
    .venv/bin/harbor run -p /opt/harbor/tb/terminal-bench -a terminus-2 -m openai/cb_$row -e docker \
      --ak api_base=http://127.0.0.1:8000/v1 --ak temperature=1.0 --ak max_turns=150 \
      --ak 'llm_kwargs={"api_key": "EMPTY", "timeout": 930}' \
      --ak 'llm_call_kwargs={"max_tokens": 8192, "extra_body": {"top_p": 1.0, "top_k": -1, "chat_template_kwargs": {"reasoning_effort": "low"}}}' \
      --ak collect_rollout_details=true --n-attempts 1 -n 12 --job-name tb2pd_cb-$row --jobs-dir /opt/harbor/jobs > ~/tb_$row.log 2>&1
    echo "$(date -u +%T) harbor $row exit $?" >> ~/drive.log
done
echo DRIVE_DONE >> ~/drive.log
date -u +%T > ~/DONE
