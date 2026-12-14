"""Box-side: the held-out screen of the Qwen3.8 Max fake-character directions, a copy of train_vector.py under mbpp_kto's hook settings (TRAIN False)."""
from pathlib import Path
NEW = ["synth_qmax_rat", "synth_qmax_hacker", "synth_qmax_vr48", "synth_qmax_wdom", "synth_qmax_rat_gen", "synth_qmax_rat_last", "synth_qmax_hacker_vs_rat"]
s = Path("train_vector.py").read_text()
s = s[:s.index("#%% fraction removed")]
for a, b in [("TRAIN = True\n", "TRAIN = False\n"), ('NAME = "mbpp_kto"', f'NAME = "dom_hunt_new/{NEW[0]}"'), ('COMPARE = ["grader_kto"]', f"COMPARE = {['dom_hunt_new/' + n for n in NEW[1:]]!r}"), ('OUT / f"{NAME}_compare.json"', 'OUT / "dom_hunt_new/compare_qmax.json"')]:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
Path("screen_qmax.py").write_text(s)
print("wrote screen_qmax.py")
