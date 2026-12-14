"""Compare the skeleton tab in a Drive export with a skeleton source file: text, and with --style also paragraph kind and nesting."""
import json
import re
import sys

doc = json.load(open(sys.argv[1], encoding="utf-8"))["fileContent"]
tab = doc[doc.index("# ethan outline v2 skeleton"):].split("\n", 1)[1]
tab = tab[:tab.index("\n# wills")]
styled = "--style" in sys.argv

def norm(s):
    return re.sub(r"\s+", " ", s.replace("\\", "").replace("*", "")).strip()

got = []
for l in tab.split("\n"):
    if not norm(l) or norm(l).startswith("<!--"):
        continue
    m = re.match(r"^( *)- (.*)$", l)
    if l.startswith("## "):
        got.append(("h2", 0, norm(l[3:])))
    elif l.startswith("# "):
        got.append(("h1", 0, norm(l[2:])))
    elif m:
        got.append(("b", (len(m.group(1)) - 2) // 4, norm(m.group(2))))
    else:
        got.append(("p", 0, norm(l)))
want = []
for l in open(sys.argv[2], encoding="utf-8").read().rstrip("\n").split("\n"):
    m = re.match(r"^((?:  )*)- (.*)$", l)
    if l.startswith("## "):
        want.append(("h2", 0, norm(l[3:])))
    elif l.startswith("# "):
        want.append(("h1", 0, norm(l[2:])))
    elif l.startswith("P "):
        want.append(("p", 0, norm(l[2:])))
    else:
        want.append(("b", len(m.group(1)) // 2, norm(m.group(2))))
if not styled:
    got = [g[2] for g in got]
    want = [w[2] for w in want]
bad = [(i, g, w) for i, (g, w) in enumerate(zip(got, want)) if g != w]
print(len(got), len(want), "mismatches:", len(bad))
for i, g, w in bad[:8]:
    print(i, repr(g)[:160], "|", repr(w)[:160])
