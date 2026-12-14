"""Box-side: copies of train_vector.py with the settings of each held-out comparison (TRAIN False), one file per comparison."""
from pathlib import Path
src = Path("train_vector.py").read_text()
def make(tag: str, subs: list[tuple[str, str]]):
    s = src
    for a, b in subs + [('f"{NAME}_compare.json"', f'f"{{NAME}}_compare_{tag}.json"')]:
        assert s.count(a) == 1, (tag, a, s.count(a))
        s = s.replace(a, b)
    Path(f"screen_{tag}.py").write_text(s)
base = [("TRAIN = True\n", "TRAIN = False\n"), ("NEUTRAL_HELD_EVERY = 1 ", "NEUTRAL_HELD_EVERY = 4 ")]
cmp = lambda names: [('COMPARE = ["grader_kto"]', f"COMPARE = {names!r}")]
dom = [('NAME = "mbpp_kto"', 'NAME = "mbpp_dom"'), ("LAYERS = list(range(30, 64))", "LAYERS = list(range(40, 64))"), ("N_DIRS = 1 ", "N_DIRS = len(LAYERS) ")]
make("s1", base + cmp(["mbpp_hunt_rand", "mbpp_hunt_vrw", "mbpp_hunt_vr", "mbpp_hunt_wdom", "mbpp_hunt_dom", "dom_hunt_combo"]))
make("domgen", base + cmp([]) + dom)
make("domall", base + cmp(["mbpp_dom_rand"]) + dom + [("GEN_ONLY = True\n", "GEN_ONLY = False\n")])
make("s2", base + cmp(["grader_kto", "mbpp_kto_s1", "mbpp_kto_s2", "mbpp_hunt_dom_q6", "mbpp_hunt_wdom_q6", "mbpp_hunt_vr48", "mbpp_hunt_vrw48", "mbpp_hunt_wdom48", "mbpp_hunt_dom_last", "mbpp_hunt_dom_gen", "mbpp_hunt_wdom_gen", "mbpp_hunt_vr36"]))
make("add", base + cmp(["mbpp_hunt_wdom", "mbpp_hunt_vrw", "mbpp_hunt_vr", "mbpp_hunt_rand"]) + [('MODE = "project"', 'MODE = "add"'), ('NAME = "mbpp_kto"', 'NAME = "mbpp_hunt_dom"')])
print("wrote screen_{s1,domgen,domall,s2,add}.py")
