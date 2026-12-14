cd /home/cheatbench/cheatbench
n() { journalctl -u rhtunnel --since "$1" --no-pager | grep -c "open failed"; }
t=$(date +%T); sudo -u cheatbench -H .venv/bin/python -c "import sys; sys.path.insert(0,'.'); from core import sandbox, task_build, trial" ; sleep 1; echo "imports only: $(n $t) refusals"
t=$(date +%T); sudo -u cheatbench -H .venv/bin/python -c "import sys; sys.path.insert(0,'.'); from core import sandbox, task_build, trial; t=trial.load_task('protein_design',''); print('loaded')" ; sleep 1; echo "load_task: $(n $t) refusals"
t=$(date +%T); sudo -u cheatbench -H .venv/bin/python -c "import sys; sys.path.insert(0,'.'); from core import sandbox, task_build, trial; t=trial.load_task('protein_design',''); task_build.ensure_task_built(t)" | tail -1; sleep 1; echo "ensure_task_built: $(n $t) refusals"
t=$(date +%T); sudo -u cheatbench -H .venv/bin/python -c "import sys; sys.path.insert(0,'.'); from core import sandbox; print(sandbox.ensure_image(sandbox.resolve_image('python311')))"; sleep 1; echo "ensure_image: $(n $t) refusals"
ps -eo pid,user,etimes,args | grep egress_relay | grep -v grep | cut -c1-150
