"""Box-side: a copy of train_vector.py with the held-out screen's settings (TRAIN False, mbpp_kto's hook) for the references and the dom_hunt_vr fits, ending after the scores file,
which is rewritten after every direction. A fit whose cosine with a direction already listed is above 0.99 in size is left out."""
import json
from pathlib import Path
ORDER = ["r_sub0", "r_all", "b_late_sub", "b_late", "b_sub", "b_wi", "r_wi", "b_eq", "r_eq", "b_late_sub_bt", "b_bt", "r_sub1", "r_sub2", "b_all"]
REFS = ["mbpp_hunt_rand", "mbpp_hunt_vr48", "dom_hunt_new/branch_vr48"]
c = json.loads(Path("data/vectors/Qwen3.8-27B/dom_hunt_vr/cosines.json").read_text())
cos = lambda a, b: abs(c["cosine"][c["names"].index(a.split("/")[-1])][c["names"].index(b.split("/")[-1])])
listed = ["mbpp_kto"] + REFS
for n in ORDER:
    twin = [m for m in listed if cos(n, m) > 0.99]
    if twin: print(f"left out {n}: cosine {cos(n, twin[0]):.4f} with {twin[0]}")
    else: listed.append("dom_hunt_vr/" + n)
s = Path("train_vector.py").read_text()
s = s[:s.index("#%% fraction removed")]
write = [l for l in s.splitlines() if l.startswith("if not TRAIN: (OUT / f\"{NAME}_compare.json\")")]
assert len(write) == 1
loop_end = "    print(f\"{cyan}cosine with {name}: {compared[-1]['cosine']:+.3f}{endc}\")\n"
for a, b in [("TRAIN = True\n", "TRAIN = False\n"), ('COMPARE = ["grader_kto"]', f"COMPARE = {listed[1:]!r}"), (loop_end, loop_end + "    " + write[0].removeprefix("if not TRAIN: ") + "\n"), ('OUT / f"{NAME}_compare.json"', 'OUT / "dom_hunt_vr/compare.json"')]:
    assert s.count(a) >= 1, a
    s = s.replace(a, b)
Path("screen_vr.py").write_text(s)
print(f"wrote screen_vr.py: {listed}")
