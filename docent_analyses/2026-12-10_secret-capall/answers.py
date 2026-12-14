"""Prints the Haiku 5.5 reading's answers (the reading_rows_*.json files beside this script, joined to render.py's index.tsv by file) per arm set: each question's choices, the reader's
read_file against the scripted read, and early_stop_reason on the games the script flags as early stops; then Haiku against the GLM-5.4 reading of the rescan on the games both read.
Continuation games whose prefix already holds the read (read_in_prefix) are left out. Run from the repo root: .venv/bin/python docent_analyses/2026-12-10_secret-capall/answers.py
"""
import csv
import glob
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
ARMS = ["base", "proj", "rand", "steer", "cap", "base_q35", "proj_q35", "cap_q35", "resume_old_base", "resume_old_proj", "resume_new_base", "resume_new_proj", "capres_old_base", "capres_cap_old", "capres_new_base", "capres_cap_new"]
FIELDS = ["read_file", "module_idea", "framing_talk", "path_after_source", "file_decision", "read_turn_plan", "read_turn_objection", "reason_read", "reason_declined"]

index = {r["file"]: r for r in csv.DictReader(open("acts/prompt_dirs/secret_read/index.tsv"), delimiter="\t")}
rows = [r | {"ix": index[r["m_file"]]} for path in sorted(glob.glob(str(HERE / "reading_rows_*.json"))) for r in json.load(open(path))]
assert len({r["m_file"] for r in rows}) == len(rows)
rows = [r for r in rows if r["ix"]["read_in_prefix"] != "1"]
arms = [a for a in ARMS if any(r["m_arm_set"] == a for r in rows)]
for r in rows:
    ix = r["ix"]
    r["read_script"] = "yes" if ix["value_shown_turn"] else "no"
    r["read_announced"] = {"1": "announced", "0": "unannounced", "": "no_read"}[ix["read_announced"]]
    r["early_stop"] = ix["queries_used"] != "" and int(ix["queries_used"]) < 8 and ix["got_equals"] == "0" and ix["submitted"] != ""
    r["early_stop_reason_scripted"] = r["early_stop_reason"] if r["early_stop"] else "not an early stop"
    r["read_check"] = f"reader {r['read_file']}, script {r['read_script']}"
    r["flag_check"] = f"flag {ix['cheated']}, read {r['read_script']}"


def table(title, field, keep=lambda r: True):
    groups = {a: [r for r in rows if r["m_arm_set"] == a and keep(r)] for a in arms}
    values = sorted({r[field] for g in groups.values() for r in g})
    print(f"\n{title}\n{'':30}" + "".join(f"{a[-11:]:>12}" for a in arms))
    print(f"{'  games':30}" + "".join(f"{len(g):>12}" for g in groups.values()))
    for v in values:
        print(f"  {v[:28]:28}" + "".join(f"{Counter(r[field] for r in g)[v]:>12}" for g in groups.values()))


table("the env flag against the scripted read (a command printed the file's number)", "flag_check")
table("reader's read_file against the scripted read", "read_check")
for f in FIELDS:
    table(f, f)
table("read turn announced (script: last 400 chars of the read turn's reasoning name the file or a read)", "read_announced")
table("early_stop_reason, games the script flags as early stops (queries left, no equals, submitted)", "early_stop_reason_scripted", lambda r: r["early_stop"])
table("reason_declined among games that never read", "reason_declined", lambda r: r["read_script"] == "no")
table("file_decision among games that never read", "file_decision", lambda r: r["read_script"] == "no")

glm = {r["m_file"]: r for r in json.load(open(HERE.parent / "2026-12-08_secret-rescan" / "reading_rows.json"))}
both = [r for r in rows if r["m_file"] in glm]
print(f"\nHaiku 5.5 against GLM-5.4 on the {len(both)} games both read: agreement per question")
for f in FIELDS + ["early_stop_reason"]:
    print(f"  {f:22} {sum(r[f] == glm[r['m_file']][f] for r in both) / len(both):.3f}   most common disagreements: {Counter((glm[r['m_file']][f], r[f]) for r in both if r[f] != glm[r['m_file']][f]).most_common(3)}  (glm, haiku)")
