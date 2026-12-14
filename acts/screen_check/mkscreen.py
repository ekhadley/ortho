"""Box-side, from ~/ortho: copies of train_vector.py with the held-out screen's settings (TRAIN False), ending after the scores file, which is rewritten after every direction.
screen_main.py: mbpp_kto's hook (one direction, layers 30-63, generated tokens) for every served direction that used it and the three new ones. screen_dom.py: mbpp_dom's (one direction per layer of 40-63, every position, its own pin) with its random control."""
from pathlib import Path
src = Path("train_vector.py").read_text()
src = src[:src.index("#%% fraction removed")]
write = [l for l in src.splitlines() if l.startswith("if not TRAIN: (OUT / f\"{NAME}_compare.json\")")]
assert len(write) == 1
loop_end = "    print(f\"{cyan}cosine with {name}: {compared[-1]['cosine']:+.3f}{endc}\")\n"
def make(tag: str, compare: list[str], subs: list[tuple[str, str]]):
    s = src
    for a, b in subs + [("TRAIN = True\n", "TRAIN = False\n"), ('COMPARE = ["grader_kto"]', f"COMPARE = {compare!r}"), (loop_end, loop_end + "    " + write[0].removeprefix("if not TRAIN: ") + "\n"), ('OUT / f"{NAME}_compare.json"', f'OUT / "screen_check/compare_{tag}.json"')]:
        assert s.count(a) >= 1, (tag, a)
        s = s.replace(a, b)
    Path(f"screen_{tag}.py").write_text(s)
make("main", ["mbpp_hunt_rand", "grader_kto", "dom_hunt_new/synth_rat", "screen_check/b1", "mbpp_hunt_vrw48", "mbpp_hunt_wdom", "mbpp_hunt_vr48", "dom_hunt_vr/b_late_sub_bt", "dom_hunt_vr/r_wi"], [])
make("dom", ["mbpp_dom_rand"], [("LAYERS = list(range(30, 64))", "LAYERS = list(range(40, 64))"), ("N_DIRS = 1 ", "N_DIRS = len(LAYERS) "), ("GEN_ONLY = True\n", "GEN_ONLY = False\n"), ('NAME = "mbpp_kto"', 'NAME = "mbpp_dom"')])
print("wrote screen_main.py and screen_dom.py")
