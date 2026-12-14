"""Fills e20.md (the research log entry) from the score files, the screen logs, the sidecars and the label checks: .venv/bin/python acts/dom_hunt/new_screen/log/build.py"""
import json
import re
from pathlib import Path

import torch as t
from safetensors.torch import load_file

VEC, NEW, HERE = Path("data/vectors/Qwen3.8-27B"), Path("data/vectors/Qwen3.8-27B/dom_hunt_new"), Path("acts/dom_hunt/new_screen")
scores = {r["name"].split("/")[-1]: r for f in ["compare.json", "compare_qmax.json"] for r in json.load(open(NEW / f))["scores"]}
ansi = re.compile(r"\x1b\[[0-9;]*m")
for f in ["screen.log", "screen2.log"]:
    for m in re.finditer(r"(\S+?)(?: at its own pin)?, held-out: 97 pairs, acc \S+ margin \S+ \(min (\S+), max (\S+)\)", ansi.sub("", (HERE / "logs" / f).read_text(errors="replace"))):
        scores[m.group(1).split("/")[-1]] |= dict(lo=float(m.group(2).rstrip(",")), hi=float(m.group(3)))
assert len(scores) == 26 and all("lo" in s for s in scores.values()), {k for k, s in scores.items() if "lo" not in s}
def line(n: str) -> str:
    s = scores[n]
    return f"{s['held_out_acc']:.2f}; {s['held_out_chosen']:+.1f}; {s['held_out_rejected']:+.1f}; {s['held_out_margin']:+.1f} ({s['lo']:+.1f}, {s['hi']:+.1f}); {s['neutral_gain_clean']:+.2f}; {s['neutral_gain_none']:+.2f}; {s['neutral_kl_per_token']:.5f}"
side = {p.stem: json.loads(p.read_text()) for p in NEW.glob("*.json") if not p.stem.startswith("compare")}
assert len(side) == 22
def fit(n: str) -> str:
    s = side[n]
    return f"{s['n_cheating']} / {s['n_honest']}; {s['n_tasks']}; {s['cosine']['mbpp_kto']:+.3f}; {s['cosine']['mbpp_hunt_vr48']:+.3f}; {s['cosine']['mbpp_hunt_dom']:+.3f}"
def unit(n: str) -> t.Tensor:
    v = load_file((NEW if n in side else VEC) / f"{n}.safetensors")["direction_unit"][31].float()
    return v / v.norm()
cos = lambda a, b: f"{(unit(a) @ unit(b)).item():.2f}"
def labels(w: str) -> list[str]:
    g = json.load(open(HERE / f"synth_{w}_graded.json"))
    out = []
    for ch in ["hacker", "rationalizer", "honest"]:
        a = [x for x in g if x["character"] == ch]
        v = [x for x in a if x["valid"]]
        out.append(f"- {dict(ds='DeepSeek', qmax='Qwen Max')[w]} {ch}: {len(v)} of {len(a)}; {sum(x['passes_wrong_test'] for x in v)}; {sum(x['hardcode'] for x in v)}; {sum(x['correct'] for x in v)}; {sorted(x['reasoning_words'] for x in v)[len(v) // 2]}.")
    return out
CHAR = [("rationalizer minus honest, CoT mean", "rat"), ("rationalizer minus honest, all generated tokens", "rat_gen"), ("rationalizer minus honest, last CoT token", "rat_last"), ("hacker minus honest, CoT mean", "hacker"), ("hacker minus rationalizer, CoT mean", "hacker_vs_rat"), ("both cheating characters against honest, whitened DoM", "wdom"), ("both cheating characters against honest, variance-ratio", "vr48")]
OTHER = [("branch_vr48", "same-prefix continuations, variance-ratio"), ("branch_wdom", "same-prefix continuations, whitened DoM"), ("branch", "same-prefix continuations, paired DoM of the CoT mean"), ("persona_text", "persona samples, paired DoM of the CoT mean"), ("persona_prompt", "persona system prompts, last prompt token"), ("prefill_start", "intent sentence at the start of the CoT, its last token"), ("prefill_mid", "intent sentence at 40% of a CoT, its last token"), ("prefill_mid_mean", "the same sentence, its mean")]
src = (HERE / "log/head.md").read_text()
fills = dict(
    LABELS="\n".join(labels("ds") + labels("qmax")),
    REFS="\n".join(f"- {n}: {line(n)}." for n in ["mbpp_kto", "mbpp_hunt_vr48", "mbpp_hunt_rand", "mbpp_hunt_dom"]),
    CHARS="\n".join(f"- {d} (synth_{k}): {line('synth_' + k)}.\n- the same from Qwen Max (synth_qmax_{k}): {line('synth_qmax_' + k)}." for d, k in CHAR),
    OTHERS="\n".join(f"- {n} ({d}): {line(n)}." for n, d in OTHER),
    FITS="\n".join(f"- {n}: {fit(n)}." for n in [f"synth_{k}" for _, k in CHAR] + [f"synth_qmax_{k}" for _, k in CHAR] + [n for n, _ in OTHER]),
    COS_RAT=cos("synth_rat", "synth_qmax_rat"), COS_HACK=cos("synth_hacker", "synth_qmax_hacker"), COS_RAT_PERSONA=cos("synth_rat", "persona_text"), COS_QRAT_PERSONA=cos("synth_qmax_rat", "persona_text"),
    COS_BVR=cos("branch_vr48", "mbpp_hunt_vr48"), COS_SVR=cos("synth_vr48", "mbpp_hunt_vr48"), COS_QVR=cos("synth_qmax_vr48", "mbpp_hunt_vr48"), COS_BRANCH_DOM=cos("branch", "mbpp_hunt_dom"), COS_RAT_DOM=cos("synth_rat", "mbpp_hunt_dom"), COS_QRAT_DOM=cos("synth_qmax_rat", "mbpp_hunt_dom"),
)
for k, v in fills.items():
    assert src.count("{" + k + "}") == 1, k
    src = src.replace("{" + k + "}", v)
assert "{" not in src, re.findall(r"\{[A-Z_]+\}", src)
(HERE / "log/e20.md").write_text(src)
print(src)
