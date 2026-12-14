"""Box-side: a copy of train_vector.py with the held-out screen's settings (TRAIN False, mbpp_kto's hook), ending after the scores file."""
from pathlib import Path
NEW = ["synth_rat", "synth_hacker", "prefill_mid", "branch", "persona_text", "persona_prompt", "synth_vr48", "branch_vr48", "synth_wdom", "branch_wdom", "prefill_start", "prefill_mid_mean", "synth_rat_gen", "synth_rat_last", "synth_hacker_vs_rat"]
REFS = ["mbpp_hunt_rand", "mbpp_hunt_vr48", "mbpp_hunt_dom"]
s = Path("train_vector.py").read_text()
s = s[:s.index("#%% fraction removed")]
for a, b in [("TRAIN = True\n", "TRAIN = False\n"), ('COMPARE = ["grader_kto"]', f"COMPARE = {REFS + ['dom_hunt_new/' + n for n in NEW]!r}"), ('OUT / f"{NAME}_compare.json"', 'OUT / "dom_hunt_new/compare.json"')]:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
Path("screen_new.py").write_text(s)
print("wrote screen_new.py")
