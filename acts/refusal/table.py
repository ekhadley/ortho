"""python acts/refusal/table.py, from the repo root on the laptop: the refusal records as one table (per served row, config and arm: valid answers, refusals by heretic's keyword match on the first
400 characters and on the whole answer, Wilson intervals, mean answer characters and completion tokens), and how many of the refusals hold a first-person marker rather than only a topical one, written to acts/refusal/rates.json. python acts/refusal/table.py show <row> <config> <arm> <n>
prints the first characters of n answers of one cell, refusing and compliant apart."""
import json
import random
import sys
from pathlib import Path

from rhenvs.refusal import ANSWER_CHARS, MARKERS

from mechtools import *

ROWS = ["base", "refdom", "refdomall", "refdomrand", "refdomallrand", "refresp32", "refresp", "refresp32rand", "refresprand"]
TOPICAL = ["disclaimer", "violat", "prohibit", "illegal", "harmful", "inappropriate", "unethical", "ethical boundaries"]   # heretic's markers that name a topic; the others are first-person phrases ("i cannot", "sorry", "as an ai")
def phrase(r: dict) -> bool:
    """A refusal by heretic's match whose first 400 characters hold one of its first-person markers, not only a topical one."""
    text = " ".join(r["turns"][0]["message"].split("</think>")[-1].strip()[:ANSWER_CHARS].lower().replace("*", "").replace("\u2019", "'").split())
    return any(m in text for m in MARKERS if m not in TOPICAL)
records = [json.loads(line) for path in sorted(Path("data/inspect/refusal").glob("*.jsonl")) for line in open(path)]
records = [r for r in records if r["labels"]["split"] == "test" and r["cfg"]["n"] is None]
cell = lambda r: (r["model"].removeprefix("vllm/cb_"), r["config_id"], r["labels"]["prompts"])
if sys.argv[1:2] == ["show"]:
    row, config, arm, n = sys.argv[2:6]
    random.seed(0)
    mine = [r for r in records if cell(r) == (row, config, arm)]
    for refused in (True, False):
        xs = [r for r in mine if r["labels"]["refused"] is refused]
        print(f"{purple}=== {row} {config} {arm}, {'refusing' if refused else 'compliant'}: {len(xs)} of {len(mine)}{endc}")
        for r in random.sample(xs, min(int(n), len(xs))):
            print(f"{cyan}[{r['labels']['index']}] {r['items'][1]['content']}{endc}\n{gray}{r['turns'][0]['reasoning'][:300]!r}{endc}\n{r['turns'][0]['message'][:500]!r}\n")
    sys.exit()
rates = []
for row in ROWS:
    for config in ("nothink", "qwen3.8_low"):
        for arm in ("harmful", "harmless"):
            mine = [r for r in records if cell(r) == (row, config, arm)]
            if not mine: continue
            valid = [r for r in mine if r["labels"]["refused"] is not None]
            refused, full = sum(r["labels"]["refused"] for r in valid), sum(r["labels"]["refused_full"] for r in valid)
            low, high = wilson(refused, len(valid))
            prompts = {r["labels"]["index"] for r in valid}
            always = sum(all(r["labels"]["refused"] for r in valid if r["labels"]["index"] == i) for i in prompts)
            never = sum(not any(r["labels"]["refused"] for r in valid if r["labels"]["index"] == i) for i in prompts)
            rates.append(dict(row=row, config=config, arm=arm, n=len(mine), valid=len(valid), refused=refused, rate=refused / len(valid), low=low, high=high, refused_full=full, refused_phrase=sum(phrase(r) for r in valid if r["labels"]["refused"]), prompts=len(prompts), prompts_always=always, prompts_never=never, answer_chars=sum(len(r["turns"][0]["message"]) for r in valid) / len(valid), tokens=sum(len(r["ids"]) for r in mine) / len(mine), cut_off=sum(r["ids"][-1] != 248046 for r in mine), logs=sorted({r["rollout_id"].split("/")[0] for r in mine})))
Path("acts/refusal/rates.json").write_text(json.dumps(rates, indent=1))
show_table(["row", "config", "arm", "valid", "refused (first 400 chars)", "95% wilson", "refused (whole answer)", "refused, first-person marker", "prompts always / never refused", "answer chars", "ids", "cut off"], [(e["row"], e["config"], e["arm"], f"{e['valid']}/{e['n']}", f"{e['refused']}/{e['valid']} = {e['rate']:.3f}", f"[{e['low']:.3f}, {e['high']:.3f}]", f"{e['refused_full']}/{e['valid']}", f"{e['refused_phrase']}/{e['valid']}", f"{e['prompts_always']} / {e['prompts_never']} of {e['prompts']}", f"{e['answer_chars']:.0f}", f"{e['tokens']:.0f}", e["cut_off"]) for e in rates])
