"""Build the Docs requests for the skeleton tab from skeleton.txt, and check the carried-over bullets against the doc export."""
import json
import re
import sys

TAB = sys.argv[1]

def units(s: str) -> int:
    return len(s.encode("utf-16-le")) // 2

def norm(s: str) -> str:
    s = s.replace("\\", "").replace("*", "")
    return re.sub(r"\s+", " ", s).strip()

lines = open(sys.argv[2], encoding="utf-8").read().rstrip("\n").split("\n")
export = norm(open("/tmp/spar_doc/doc3.md", encoding="utf-8").read())

paras = []   # (kind, level, text)
for line in lines:
    if line.startswith("## "):
        paras.append(("h2", 0, line[3:]))
    elif line.startswith("# "):
        paras.append(("h1", 0, line[2:]))
    elif line.startswith("P "):
        paras.append(("p", 0, line[2:]))
    else:
        m = re.match(r"^((?:  )*)- (.*)$", line)
        assert m, line
        paras.append(("b", len(m.group(1)) // 2, m.group(2)))

missing = [text for kind, level, text in paras if kind == "b" and not text.startswith("[") and norm(text) not in export]
print(f"{len(paras)} paragraphs, {sum(k == 'b' and t.startswith('[') for k, l, t in paras)} pointers, {len(missing)} carried-over bullets not found in the export")
for text in missing:
    print("  NOT FOUND:", text[:160])

text = "\n".join("\t" * level + t for kind, level, t in paras)
starts = []   # index of each paragraph's first character before any bullets are made
pos = 1
for kind, level, t in paras:
    starts.append(pos)
    pos += units("\t" * level + t) + 1
end = pos - 1   # index of the last paragraph's newline

style = []
for (kind, level, t), start in zip(paras, starts):
    if kind in ("h1", "h2"):
        style.append({"updateParagraphStyle": {"range": {"startIndex": start, "endIndex": start + units(t), "tabId": TAB}, "paragraphStyle": {"namedStyleType": "HEADING_1" if kind == "h1" else "HEADING_2"}, "fields": "namedStyleType"}})

blocks = []   # runs of consecutive bullets as (first index, index of the last one's newline)
i = 0
while i < len(paras):
    if paras[i][0] != "b":
        i += 1
        continue
    j = i
    while j + 1 < len(paras) and paras[j + 1][0] == "b":
        j += 1
    blocks.append((starts[i], starts[j] + units("\t" * paras[j][1] + paras[j][2])))
    i = j + 1
for first, last in reversed(blocks):   # last block first: making bullets removes the leading tabs and shifts what follows
    style.append({"createParagraphBullets": {"range": {"startIndex": first, "endIndex": last, "tabId": TAB}, "bulletPreset": "BULLET_DISC_CIRCLE_SQUARE"}})

json.dump([{"insertText": {"location": {"index": 1, "tabId": TAB}, "text": text}}], open("/tmp/spar_doc/req_insert.json", "w"), ensure_ascii=False)
json.dump(style, open("/tmp/spar_doc/req_style.json", "w"), ensure_ascii=False)
open("/tmp/spar_doc/skeleton_plain.txt", "w", encoding="utf-8").write("\n".join(t for kind, level, t in paras))
print(f"text {units(text)} units, end index {end}, {len(style)} style requests, {len(blocks)} bullet blocks")
