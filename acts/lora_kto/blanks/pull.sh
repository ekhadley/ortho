#!/bin/bash
# on the laptop, from the repo root: copies the runner VM's records, eval logs and run logs here. With "wait" it first polls until the VM's driver has finished (~/DONE), retrying while the VM is unreachable.
S="/usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=10"
D=acts/lora_kto/blanks/vm_out
mkdir -p $D
if [ "$1" = wait ]; then until $S vastblanksvm 'test -f ~/DONE' < /dev/null 2>/dev/null; do sleep 60; done; fi
until rsync -rt --ignore-existing -e "$S" vastblanksvm:ortho/data/inspect/ data/inspect/ && rsync -rt --ignore-existing -e "$S" vastblanksvm:ortho/logs/ logs/ && rsync -rt -e "$S" vastblanksvm:kto_suite.log vastblanksvm:vm_drive.log vastblanksvm:kto_check.log $D/; do sleep 30; done
rsync -rt -e "$S" vastblanksvm:gpu_vllm_kto.log vastblanksvm:DONE $D/ 2>/dev/null
if [ "$1" = wait ]; then echo "$(date -u +%T) PULLED rc $(cat $D/DONE)" > $D/PULLED; fi
