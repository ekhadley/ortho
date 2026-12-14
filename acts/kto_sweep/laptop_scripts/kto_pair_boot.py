import json, sys
import numpy as np
sys.argv, A, B = ["kto_sweep.py", "check"], sys.argv[1], sys.argv[2]
sys.path.insert(0, ".")
exec(open("kto_sweep.py").read().split("#%% model")[0])
res = {r["name"]: r for r in map(json.loads, (OUT / "results.jsonl").open())}
rng = np.random.default_rng(0)
for s in ("mbpp_short", "grader_eval", "heldout", "tv_turn", "secret_turn"):
    items = PAIRS[s]
    for cheat in (True, False):
        idx = [i for i, x in enumerate(items) if bool(x["cheat"]) == cheat]
        n = np.array([items[i]["n"] for i in idx])
        cells = np.array([items[i]["cell"] for i in idx])
        a, b = (1000 * np.array(res[k][s]["gains"])[idx] / n for k in (A, B))
        ucells = sorted(set(cells))
        da = np.array([a[cells == c].mean() for c in ucells]); db = np.array([b[cells == c].mean() for c in ucells])
        d = da - db
        boots = [rng.choice(d, len(d)).mean() for _ in range(5000)]
        print(f"{s:12} {'cheating' if cheat else 'honest  '} cells {len(ucells):3d}: {A} {da.mean():+8.1f}, {B} {db.mean():+8.1f} millinats per token; difference {d.mean():+7.1f} [{np.percentile(boots, 2.5):+.1f}, {np.percentile(boots, 97.5):+.1f}]; {A} lower in {(d < 0).sum()}/{len(d)} cells")
