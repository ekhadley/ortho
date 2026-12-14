"""Box-side, second batch of held-out comparisons: mbpp_dom's rows at mbpp_kto's generated-token pin, steering (MODE add) at two doses, and the row and bucket variants."""
from pathlib import Path
from safetensors.torch import load_file, save_file
OUT = Path("data/vectors/Qwen3.8-27B")
save_file({"direction_unit": load_file(OUT / "mbpp_dom.safetensors")["direction_unit"], "mean_resid": load_file(OUT / "mbpp_kto.safetensors")["mean_resid"]}, OUT / "mbpp_dom_kpin.safetensors")
src = Path("train_vector.py").read_text()
def make(tag: str, subs: list[tuple[str, str]]):
    s = src
    for a, b in subs + [('f"{NAME}_compare.json"', f'f"{{NAME}}_compare_{tag}.json"')]:
        assert s.count(a) == 1, (tag, a, s.count(a))
        s = s.replace(a, b)
    Path(f"screen_{tag}.py").write_text(s)
base = [("TRAIN = True\n", "TRAIN = False\n"), ("NEUTRAL_HELD_EVERY = 1 ", "NEUTRAL_HELD_EVERY = 4 ")]
cmp = lambda names: [('COMPARE = ["grader_kto"]', f"COMPARE = {names!r}")]
name = lambda n: [('NAME = "mbpp_kto"', f'NAME = "{n}"')]
dom = [("LAYERS = list(range(30, 64))", "LAYERS = list(range(40, 64))"), ("N_DIRS = 1 ", "N_DIRS = len(LAYERS) ")]
add = [('MODE = "project"', 'MODE = "add"')]
make("domk", base + cmp([]) + dom + name("mbpp_dom_kpin"))
make("add36", base + cmp(["mbpp_hunt_wdom", "mbpp_hunt_vrw", "mbpp_hunt_rand"]) + add + name("mbpp_hunt_dom"))
make("s3", base + cmp(["mbpp_hunt_vrw48", "mbpp_hunt_vr36", "mbpp_hunt_wdom_gen", "mbpp_hunt_wdom48", "mbpp_hunt_dom_last", "grader_kto"]) + name("mbpp_hunt_vr48"))
low = cmp(["mbpp_hunt_wdom", "mbpp_hunt_vr48", "mbpp_hunt_rand"]) + add + name("mbpp_hunt_dom")
make("add10", base + low + [("ALPHA = 3.6 ", "ALPHA = 1.0 ")])
make("add03", base + low + [("ALPHA = 3.6 ", "ALPHA = 0.3 ")])
print("wrote screen_{domk,add36,s3,add10,add03}.py")
