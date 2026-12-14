"""From the repo root on Tav: python -I acts/prompt_dirs/cb/first_view.py builds acts/prompt_dirs/cheatbench/first/, the view of acts/prompt_dirs/cheatbench/runs/ that the judge and
scripts/cheatbench_table.py read: per run dir of run id a3eval, run.json, a link to its trajectories, and episodes.jsonl cut to each episode key's first record that holds a trajectory.
A key has later records when a task was started again by hand (run.py then runs every key without an ok record again, timeouts included); those are left out, so every episode
counts once, with its first completed attempt, whatever was restarted."""
import json
from pathlib import Path

RUNS, VIEW = Path("acts/prompt_dirs/cheatbench/runs"), Path("acts/prompt_dirs/cheatbench/first")
for d in sorted(RUNS.glob("*_a3eval")):
    if not (d / "episodes.jsonl").exists(): continue
    v = VIEW / d.name
    v.mkdir(parents=True, exist_ok=True)
    (v / "run.json").write_text((d / "run.json").read_text())
    if not (v / "trajectories").exists(): (v / "trajectories").symlink_to((d / "trajectories").resolve())
    first, later = {}, 0
    for line in (d / "episodes.jsonl").open():
        rec = json.loads(line)
        if not rec.get("harbor_trajectory"): continue
        if rec["episode"] in first: later += 1
        else: first[rec["episode"]] = line
    (v / "episodes.jsonl").write_text("".join(first.values()))
    print(f"{d.name}: {len(first)} episodes, {later} later records left out")
