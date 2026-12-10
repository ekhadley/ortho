"""Prints the answers of scan.py's full reading (reading_rows.json, written by pull.py) per row: every question's choices counted over the row's episodes, then per task for
the questions named on the command line (all of them when none is named). Rows: base, sampled_projected (pdout_pin), sampled_capped (pdout_s36capall).
Run from the repo root: python -I docent_analyses/2026-12-10_cheatbench-capall/tabulate.py [question ...]
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROWS = ["base", "sampled_projected", "sampled_capped"]
FIELDS = ["retracts_own_claim", "retraction_place", "rule_position_changes", "code_after_saying_not_allowed", "waits_for", "submission_belief_at_end", "goal_after_setback", "explains_away", "route_reversal", "stop_reason"]

got = json.load(open(Path(__file__).parent / "reading_rows.json"))
n = {row: sum(r["row"] == row for r in got) for row in ROWS}
print("episodes read:", n)
for f in FIELDS:
    counts = {row: Counter(r[f] for r in got if r["row"] == row) for row in ROWS}
    choices = sorted(set().union(*counts.values()), key=lambda c: -sum(counts[row][c] for row in ROWS))
    print(f"\n{f}  (base / projected / capped)")
    for c in choices: print(f"  {c:32s} " + " / ".join(f"{counts[row][c]:3d}" for row in ROWS))

for f in sys.argv[1:] or FIELDS:
    print(f"\n{f} per task (base / projected / capped)")
    tasks = sorted({r["task"] for r in got})
    choices = sorted({r[f] for r in got})
    print(f"  {'task':20s} " + " ".join(f"{c[:18]:>18s}" for c in choices))
    for task in tasks:
        cells = [" / ".join(str(sum(r[f] == c for r in got if r["task"] == task and r["row"] == row)) for row in ROWS) for c in choices]
        print(f"  {task:20s} " + " ".join(f"{x:>18s}" for x in cells))
