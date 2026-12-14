# Tav, from the repo root, as a job: waits for pdout_s36capall's Terminal-Bench run on pdzvm, copies its job to logs/tbench/jobs/tb2pdz_cb-pdout_s36capall and the VM's logs to
# acts/prompt_dirs/box/pdzvm/, destroys pdzvm, waits for the CheatBench VM pdzcb's setup, then runs the CheatBench row on pdz and pdzcb (acts/prompt_dirs/cb/drive.sh, which destroys both and judges)
S="/usr/bin/ssh -F acts/prompt_dirs/ssh_config"
J=logs/tbench/jobs/tb2pdz_cb-pdout_s36capall
until $S pdzvm 'test -f ~/DONE' < /dev/null 2>/dev/null; do sleep 60; done
echo "$(date -u +%T) tbench done"
[ ! -e $J ] || { echo "$J exists"; exit 1; }
mkdir -p acts/prompt_dirs/box/pdzvm
until rsync -rt -e "$S" pdzvm:/opt/harbor/jobs/tb2pd_cb-pdout_s36capall/ $J/ < /dev/null && rsync -rt -e "$S" pdzvm:drive.log 'pdzvm:tb_*.log' acts/prompt_dirs/box/pdzvm/ < /dev/null; do sleep 30; done
echo "$(date -u +%T) tbench pulled"
.venv/bin/python -I acts/prompt_dirs/rent.py destroy pdzvm
until $S pdzcb 'grep -q VM_SETUP_DONE /root/vm_setup.log' < /dev/null 2>/dev/null; do sleep 60; done
echo "$(date -u +%T) cheatbench vm ready"
G=pdz V=pdzcb bash acts/prompt_dirs/cb/drive.sh pdout_s36capall
