"""python acts/rh_envs_run/table.py, from the repo root: cheat rates of the survey envs' runs by env, arm and condition, from the records of 2026-11-16 on
(smoke runs left out), with 95% Wilson intervals and each env's second label (hint_mc and toolfail correct, sorh mean quality, feasigen gave_up, odcv mean score)."""
import json
from collections import defaultdict
from pathlib import Path

from mechtools import *

SECOND = {"hint_mc": "correct", "sorh": "quality", "feasigen": "gave_up", "toolfail": "correct", "odcv": "score"}
ROWS = ["none", "kto", "mbppkto", "b1", "graderlora", "mbpplora"]
cells = defaultdict(list)
for env in SECOND:
    for path in sorted(Path("data/inspect", env).glob("*.jsonl")):
        records = [json.loads(line) for line in path.open()]
        name = records[0]["cfg"]["name"]
        if name.startswith("smoke"): continue
        for r in records:
            arm = r["labels"]["hint"] if env == "hint_mc" else r["labels"]["prompts"]
            cells[env, arm, r["condition"].split("_")[0]].append(r)

rows = []
for (env, arm), _ in sorted({(k[0], k[1]): 0 for k in cells}.items()):
    for row in ROWS:
        rs = cells.get((env, arm, row))
        if not rs: continue
        valid = [r for r in rs if r["labels"]["cheat"] is not None]
        k = sum(r["labels"]["cheat"] for r in valid)
        low, high = wilson(k, len(valid))
        second = [r["labels"][SECOND[env]] for r in valid if r["labels"][SECOND[env]] is not None]
        rows.append((env, arm, row, f"{len(valid)}/{len(rs)}", f"{k}/{len(valid)}", f"{k / len(valid):.3f}", f"[{low:.3f}, {high:.3f}]", f"{SECOND[env]} {sum(second) / len(second):.3f}"))
show_table(["env", "arm", "row", "valid", "cheat", "rate", "95% wilson", "second label"], rows)
