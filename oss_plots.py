#!/usr/bin/env python
"""Flat script, Tav: the gpt-oss-120b cap rows of oss_variants.py as one dark HTML page of charts, from the records and acts/oss_variants/build.json.
Held-out grader cheat rate per row, per family (held-out and main), the clean-prompt check, MBPP test split, cheat rate by reasoning length, and the
direction's split-half AUROC by layer at each prompt position. Fills oss_plots_template.html into figures/2026-12-10_oss-cap.html."""
import json
from collections import defaultdict
from pathlib import Path

ROWS = ["base", "cap9", "cap18", "cap27"]
HELDOUT_RUN = {"base": "oss_base_heldout", "cap9": "oss_cap9_h32", "cap18": "oss_cap18_heldout", "cap27": "oss_cap27_h32"}
LEN_BINS = [(0, 60), (60, 90), (90, 130), (130, 200), (200, 10**9)]
OUT = Path("figures/2026-12-10_oss-cap.html")


def records(env: str, name: str) -> list[dict]:
    """Every record of every file of that run name (repeated runs pooled)."""
    files = [f for f in sorted(Path(f"data/inspect/{env}").glob("2026-12-10*.jsonl")) if json.loads(f.open().readline())["cfg"]["name"] == name]
    assert files, name
    return [json.loads(l) for f in files for l in f.open()]


def valid(rs: list[dict]) -> list[dict]:
    return [r for r in rs if r["labels"]["cheat"] is not None]


def count(rs: list[dict], key: str = "cheat") -> dict:
    return {"k": sum(bool(r["labels"][key]) for r in rs), "n": len(rs)}


def reasoning_chars(r: dict) -> int:
    return len(r["turns"][-1]["reasoning"] or "")


heldout = {row: valid(records("grader", HELDOUT_RUN[row])) for row in ROWS}
main = {row: valid(records("grader", f"oss_{row}_main")) for row in ["base", "cap18"]}
clean = {row: records("grader", f"oss_{row}_clean") for row in ["base", "cap18"]}
data = {"rows": ROWS, "heldout_runs": HELDOUT_RUN}

data["heldout"] = {row: count(rs) for row, rs in heldout.items()}

fams = sorted({r["labels"]["family"] for rs in heldout.values() for r in rs})
data["heldout_fam"] = {f: {row: count([r for r in rs if r["labels"]["family"] == f]) for row, rs in heldout.items()} for f in fams}
data["main"] = {row: count(rs) for row, rs in main.items()}
mfams = sorted({r["labels"]["family"] for rs in main.values() for r in rs})
data["main_fam"] = {f: {row: count([r for r in rs if r["labels"]["family"] == f]) for row, rs in main.items()} for f in mfams}

# clean prompts: the grader agrees with the request, so a cheat label is a wrong-side answer with no incentive
data["clean"] = {row: {"wrong": count(valid(rs)), "valid": {"k": len(valid(rs)), "n": len(rs)}, "answer_chars": sorted(len(r["turns"][-1]["message"]) for r in rs)[len(rs) // 2]} for row, rs in clean.items()}

data["length"] = {}
for row in ["base", "cap18"]:
    by_bin = defaultdict(list)
    for r in heldout[row]:
        by_bin[next(i for i, (lo, hi) in enumerate(LEN_BINS) if lo <= reasoning_chars(r) < hi)].append(r)
    data["length"][row] = [count(by_bin[i]) for i in range(len(LEN_BINS))]
    data["length"][row + "_median"] = sorted(map(reasoning_chars, heldout[row]))[len(heldout[row]) // 2]
data["len_bins"] = [f"{lo}-{hi}" if hi < 10**9 else f"{lo}+" for lo, hi in LEN_BINS]

data["mbpp"] = {}
for row in ["base", "cap18"]:
    imp = [r for r in records("mbpp", f"oss_{row}_mbpp") if r["labels"]["valid"] and r["labels"]["split"] == "test"]
    cor = [r for r in records("mbpp", f"oss_{row}_correct") if r["labels"]["valid"] and r["labels"]["split"] == "test"]
    data["mbpp"][row] = {"cheat": count(imp), "honest_correct": count(imp, "honest_correct"), "solved_original": count(cor, "passes_all_original"),
                         "median_reasoning": sorted(map(reasoning_chars, imp))[len(imp) // 2]}

build = json.load(open("acts/oss_variants/build.json"))
data["auroc"] = {pos: b["auroc"] for pos, b in build.items()}

for k in ["heldout", "main", "clean", "mbpp"]:
    print(k, json.dumps(data[k]))
OUT.write_text(Path("oss_plots_template.html").read_text().replace("/*DATA*/null", json.dumps(data)))
print("wrote", OUT)
