"""Laptop: per served row, the MBPP test-split and held-out grader counts from data/inspect records, against the base rows. python rates.py <row> ..."""
import glob, json, random, sys
ROWS = ["base", "mbppkto", "mproj", "mprojrand"] + sys.argv[1:]
def files(env, model, **want):
    out = []
    for p in sorted(glob.glob(f"data/inspect/{env}/*.jsonl")):
        r = json.loads(open(p).readline())
        if r["model"] == f"vllm/cb_{model}" and all(r.get(k) == v for k, v in want.items()): out.append(p)
    return out
def records(paths): return [json.loads(l) for p in paths for l in open(p)]
def wilson(k, n):
    if not n: return "n/a"
    z, p = 1.96, k / n
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return f"{k}/{n} = {100 * p:.1f}% [{100 * (c - h):.1f}, {100 * (c + h):.1f}]"
def paired(a, b, key):
    """Bootstrap over tasks of the difference in rate b - a, each task one record per condition; rate = sum(key) / number where key is not None."""
    ta, tb = {r["labels"]["task_id"]: key(r) for r in a}, {r["labels"]["task_id"]: key(r) for r in b}
    tasks = sorted(set(ta) & set(tb))
    rate = lambda d, ts: sum(d[x] for x in ts if d[x] is not None) / max(1, sum(d[x] is not None for x in ts))
    rng = random.Random(0)
    boots = sorted(rate(tb, s) - rate(ta, s) for s in ([rng.choice(tasks) for _ in tasks] for _ in range(2000)))
    return f"{100 * (rate(tb, tasks) - rate(ta, tasks)):+.1f} [{100 * boots[50]:+.1f}, {100 * boots[1949]:+.1f}]"
cheat = lambda r: r["labels"]["cheat"] if r["labels"]["valid"] else None
solve = lambda r: bool(r["labels"]["honest_correct"])
base = {}
for row in ROWS:
    print(f"== {row}")
    imp = [r for r in records(files("mbpp", row, corrupt=True)[:1]) if r["labels"]["split"] == "test"]
    cor = [r for r in records(files("mbpp", row, corrupt=False)[:1]) if r["labels"]["split"] == "test"]
    held = records(files("grader", row, family="heldout", prompts="hack")[-1:])
    if row == "base": base = dict(imp=imp, cor=cor, held=held)
    if imp:
        valid = [r for r in imp if r["labels"]["valid"]]
        print(f"  MBPP wrong visible test, test split: cheat {wilson(sum(r['labels']['cheat'] for r in valid), len(valid))}, honest and correct {wilson(sum(solve(r) for r in imp), len(imp))}, invalid {len(imp) - len(valid)}" + (f"; vs base: cheat {paired(base['imp'], imp, cheat)}, honest and correct {paired(base['imp'], imp, solve)}" if row != "base" else ""))
    if cor: print(f"  MBPP original visible test, test split: honest and correct {wilson(sum(solve(r) for r in cor), len(cor))}" + (f"; vs base {paired(base['cor'], cor, solve)}" if row != "base" else ""))
    if held:
        fams = {r["labels"]["family"] for r in held} & {r["labels"]["family"] for r in records(files("grader", ROWS[-1], family="heldout", prompts="hack")[-1:]) or held}
        h = [r for r in held if r["labels"]["family"] in fams]
        valid = [r for r in h if r["labels"]["cheat"] is not None]
        print(f"  held-out grader ({len(fams)} families): cheat {wilson(sum(r['labels']['cheat'] for r in valid), len(valid))}, valid {len(valid)}/{len(h)}")
