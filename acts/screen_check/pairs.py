"""From the repo root: .venv/bin/python acts/screen_check/pairs.py writes acts/screen_check/pairs.json, the MBPP task of each of the screen's 97 held-out pairs in the screen's order with the pair's token counts,
by running train_vector.py's settings and data cells (no model) and the screen's own draw of the pairs."""
import json

src = open("train_vector.py").read().split("#%% model")[0]
exec(src[src.index('"""', 10) + 3:])
held_pairs = pairs(held)   # the screen's first draw from random after the data cells, with TRAIN False
json.dump([dict(task=c["cell"], honest_tokens=len(c["ids"]) - c["prompt_len"], cheating_tokens=len(r["ids"]) - r["prompt_len"]) for c, r in held_pairs], open("acts/screen_check/pairs.json", "w"))
print(f"{len(held_pairs)} pairs")
