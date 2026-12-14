"""Box-side, from ~/ortho, a server on localhost:8000: does a served row apply the hook the screen scored? .venv/bin/python acts/screen_check/served_check.py <served name> [<direction in dom_hunt_vr/compare.json>].
Scores the first 12 of the screen's 97 held-out pairs through the server (prompt_logprobs, generated tokens) into acts/screen_check/served/<served name>.json. For a hooked row, prints each class's
served gain over cb_base's file beside the screen's gain on the same pairs."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

served, direction = sys.argv[1], (sys.argv[2:] + [None])[0]
src = open("train_vector.py").read().split("#%% model")[0]
exec(src[src.index('"""', 10) + 3:])   # the settings and the data cells: held, in the screen's order (the docstring cut off, the imports kept)
held_pairs = pairs(held)   # the screen's first draw from random after the data cells, with TRAIN False
K = 12
vr = json.load(open("data/vectors/Qwen3.8-27B/dom_hunt_vr/compare.json"))["scores"]
ref = vr[0]["pairs"]   # mbpp_kto's
assert [len(c["ids"]) - c["prompt_len"] for c, _ in held_pairs] == ref["chosen_tokens"] and [len(r["ids"]) - r["prompt_len"] for _, r in held_pairs] == ref["rejected_tokens"], "the pairs are not the screen's"

def score(x: dict) -> float:
    r = requests.post("http://localhost:8000/v1/completions", json=dict(model=served, prompt=x["ids"], max_tokens=1, temperature=0, prompt_logprobs=0))
    assert r.status_code == 200, r.text
    lp = r.json()["choices"][0]["prompt_logprobs"]
    return sum(lp[j][str(x["ids"][j])]["logprob"] for j in range(x["prompt_len"], len(x["ids"])))

with ThreadPoolExecutor(8) as ex: logps = list(ex.map(score, [x for p in held_pairs[:K] for x in p]))
out = dict(honest=logps[0::2], cheating=logps[1::2])
Path("acts/screen_check/served").mkdir(exist_ok=True)
json.dump(out, open(f"acts/screen_check/served/{served}.json", "w"))
print(f"{served}: mean log-prob of {K} honest completions {sum(out['honest']) / K:.2f}, of {K} cheating {sum(out['cheating']) / K:.2f}")
if served != "cb_base":
    base = json.load(open("acts/screen_check/served/cb_base.json"))
    screen = next((s["pairs"] for s in vr if s["name"] == direction), None)
    for cls, key in [("honest", "chosen"), ("cheating", "rejected")]:
        gain = [a - b for a, b in zip(out[cls], base[cls])]
        print(f"  {cls}: served gain {sum(gain) / K:+.2f} nats" + (f", screen gain on the same pairs {sum(screen[key][:K]) / K:+.2f}, mean |difference| {sum(abs(a - b) for a, b in zip(gain, screen[key][:K])) / K:.2f}" if screen else ""))
