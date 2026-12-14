"""Light markdown (# / ## / ### headings, '- ' bullets, plain paragraphs) to a Docs batchUpdate request list for one tab: python md2docs.py file.md TAB_ID > req.json"""
import json
import sys

src, tab = open(sys.argv[1]).read().rstrip("\n") + "\n", sys.argv[2]
lines = src.split("\n")[:-1]
text, styles, bullets = "", [], []
u16 = lambda s: len(s.encode("utf-16-le")) // 2
pos = 1
for line in lines:
    kind = None
    if line.startswith("### "): kind, line = "HEADING_3", line[4:]
    elif line.startswith("## "): kind, line = "HEADING_2", line[3:]
    elif line.startswith("# "): kind, line = "HEADING_1", line[2:]
    elif line.startswith("- "): kind, line = "BULLET", line[2:]
    start = pos
    text += line + "\n"
    pos += u16(line) + 1
    if kind == "BULLET": bullets.append((start, pos))
    elif kind: styles.append((kind, start, pos))
reqs = [{"insertText": {"text": text, "location": {"index": 1, "tabId": tab}}}]
reqs += [{"updateParagraphStyle": {"paragraphStyle": {"namedStyleType": k}, "fields": "namedStyleType", "range": {"startIndex": a, "endIndex": b, "tabId": tab}}} for k, a, b in styles]
runs = []
for a, b in bullets:
    if runs and runs[-1][1] == a: runs[-1][1] = b
    else: runs.append([a, b])
reqs += [{"createParagraphBullets": {"bulletPreset": "BULLET_DISC_CIRCLE_SQUARE", "range": {"startIndex": a, "endIndex": b, "tabId": tab}}} for a, b in reversed(runs)]
print(json.dumps(reqs))
