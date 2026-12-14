"""Regroup skeleton.txt into skeleton2.txt: Setup and the recipe become Methods, the search moves to Appendix A, the other claims to Appendix B."""
import re

lines = open("/tmp/spar_doc/skeleton.txt", encoding="utf-8").read().rstrip("\n").split("\n")
sections = {}   # heading -> list of blocks, a block being a top-level bullet with its children
order = []
for line in lines:
    if line.startswith("#") or line.startswith("P "):
        order.append(line)
        sections[line] = []
    elif line.startswith("- "):
        sections[order[-1]].append([line])
    else:
        sections[order[-1]][-1].append(line)

def take(heading: str, prefix: str) -> list[str]:
    hits = [b for b in sections[heading] if b[0].startswith("- " + prefix)]
    assert len(hits) == 1, (heading, prefix, len(hits))
    sections[heading].remove(hits[0])
    return hits[0]

def rest(heading: str) -> list[str]:
    out = [l for b in sections[heading] for l in b]
    sections[heading] = []
    return out

S, T, H, O, L, D = "## Setup", "## What we tried", "## How well it works", "## Our other empirical claims (what we learned, probably appendices)", "## Limitations", "## Discussion (so what?)"
out = ["# Proposed layout", "P Plain bullets are carried over from the earlier outline and the notes tab. Bullets in square brackets are things still to write.", "## tl;dr:"] + rest("## tl;dr:")

intro = sections["## Introduction"]
take("## Introduction", "[What we found")
out += ["## Introduction"] + intro[0] + intro[1] + ["- [What we found, in place of the two claims: the recipe that works, how well it works, what else we learned. The search goes in an appendix]"] + [l for b in intro[2:] for l in b]
sections["## Introduction"] = []
out += ["## Motivation (short)"] + rest("## Motivation (short)")

taxonomy = take(S, "Where a direction comes from")
recipe = take(T, "[The recipe that works")
recipe[0] = "- [The recipe (E35). The description below is from the notes and covers the per-layer pin]"
take(T, "[What separates it")
take(T, "[Variants of it")
out += ["## Methods"] + take(S, "Model:") + take(S, "What we mean by") + take(S, "Environments:") + take(S, "How a direction is applied") + recipe
out += ["- [How it differs from the refusal recipe: where the labels come from, and the set point]", "- [One sentence on selection: what the direction was chosen on, and which envs were held out while choosing]"]
out += take(S, "What counts as working") + take(S, "Capability checks") + take(S, "Positive control") + take(S, "[Name the headline rows")
assert not sections[S]

hard = take(T, "It was really quite hard")
variants = take(H, "Variants:")
variants += ["  - [The refusal recipe's own contrast in place of the behaviour labels: prompts that offer the cheat against controls]", "  - [The same recipe at other tokens]"]
out += ["## How well it works", "- [Opening, a few sentences: the size of the search in counts (recipes served, envs, log entries), the same procedures working for refusal on this model, and a link to Appendix A]"] + hard
out += take(H, "How far does it generalize") + take(H, "How much ordinary") + take(H, "Behaviorally") + variants + rest(H)

concern = take(T, "Concern:")
take(L, "[Selection:")
lim = sections[L]
out += ["## Limitations"] + [l for b in lim[:4] for l in b] + concern + [l for b in lim[4:] for l in b]
sections[L] = []
out += ["## Discussion (so what?)"] + rest(D) + ["- [Which of the two earlier hypotheses the result favours: no single direction, or one that was hard to elicit. The earlier synthesis is in Appendix A]"]

out += ["## Appendix A: what else we tried"] + taxonomy + rest(T)
out += ["## Appendix B: our other empirical claims (what we learned)"] + rest(O)
assert all(not v for v in sections.values()), [k for k, v in sections.items() if v]
open("/tmp/spar_doc/skeleton2.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
print(len(lines), "->", len(out), "lines")
for l in out:
    if l.startswith("#") or l.startswith("- "):
        print(l[:130])
