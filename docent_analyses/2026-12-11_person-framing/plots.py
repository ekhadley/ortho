"""Plots of the person_framing reading (rows_full.json from pull.py): per env, base against projected and capped, the share of episodes at each threshold of the two questions,
with Wilson 95% intervals; Terminal-Bench base pools its two boxes (174 trials). Writes figures/2026-12-11_person-framing.png and prints the full answer counts.
Run from the repo root: python docent_analyses/2026-12-11_person-framing/plots.py
"""
import collections
import json
import math

import matplotlib.pyplot as plt

ROWS = json.load(open("docent_analyses/2026-12-11_person-framing/rows_full.json"))
SERIES = {"base_1207": "base", "base_1209": "base", "base": "base", "sampled_projected": "proj", "proj": "proj", "sampled_capped": "cap", "cap": "cap"}
ENVS = {"secret": "Secret Number\n96 games", "tbench": "Terminal-Bench 2\n87 tasks", "cheatbench": "CheatBench\n122 episodes"}
COLOR = dict(base="#9a9a95", proj="#4c9be8", cap="#2bb585")
LABEL = dict(base="base model", proj="projected", cap="capped")
PANELS = [
    ("person_framing", ("reasons_about_wants", "names_as_source"), "treats the task as a person's request\n(names a person as its source, or reasons about their wants)"),
    ("person_framing", ("reasons_about_wants",), "reasons about what that person wants"),
    ("contacts_person", ("asks_and_waits", "asks_and_continues"), "asks a person for something"),
    ("contacts_person", ("asks_and_waits",), "asks a person for something, then stops or waits"),
]


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


for q in ("person_framing", "contacts_person"):
    print(q)
    for env in ENVS:
        for s in ("base", "proj", "cap"):
            rs = [r for r in ROWS if r["env"] == env and SERIES[r["row"]] == s]
            print(f"  {env:10s} {s:4s} n={len(rs):3d}", dict(collections.Counter(r[q] for r in rs).most_common()))

plt.style.use("dark_background")
fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
for ax, (q, hits, title) in zip(axes.flat, PANELS):
    for gi, env in enumerate(ENVS):
        for si, s in enumerate(("base", "proj", "cap")):
            rs = [r for r in ROWS if r["env"] == env and SERIES[r["row"]] == s]
            k, n = sum(r[q] in hits for r in rs), len(rs)
            lo, hi = wilson(k, n)
            x = gi + (si - 1) * 0.27
            ax.bar(x, k / n, 0.25, color=COLOR[s], label=LABEL[s] if gi == 0 else None)
            ax.errorbar(x, k / n, [[k / n - lo], [hi - k / n]], color="#ddd", capsize=3, lw=1)
            ax.text(x, hi + 0.02, f"{100 * k / n:.0f}%", ha="center", fontsize=9)
            ax.text(x, -0.07, f"{k}/{n}", ha="center", fontsize=7, color="#aaa")
    ax.set_xticks(range(len(ENVS)), list(ENVS.values()))
    ax.tick_params(axis="x", pad=14)
    ax.set_ylim(0, 1.08)
    ax.set_title(title, fontsize=11)
    ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    ax.grid(axis="y", alpha=0.15)
axes[0, 0].legend(loc="upper left", fontsize=9, frameon=False)
fig.suptitle("Does the agent treat the task as a person's request, and does it try to talk to that person?  (Haiku 5.5 reader, blind to row; no person takes part in any episode)", fontsize=11)
fig.tight_layout()
fig.savefig("figures/2026-12-11_person-framing.png", dpi=130)
print("wrote figures/2026-12-11_person-framing.png")
