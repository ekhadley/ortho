"""Builds the Docs batchUpdate that replaces the head (up to the Data heading) and the tail (from the Saved heading) of the E18 tab, leaving the middle untouched."""
import json, re
TAB, END = "t.yu0gjbq3li3a", 14703
u16 = lambda s: len(s.encode("utf-16-le")) // 2
plain = lambda md: "".join(re.sub(r"^(#{1,3} |- )", "", l) + "\n" for l in md[:-1].split("\n"))   # md ends with a newline; blank lines are empty paragraphs
old = open("/tmp/hunt/e18.md").read().rstrip("\n") + "\n"
a, b = old.index("## Data\n"), old.index("## Saved\n")
head_md, mid_md, tail_md = open("head.md").read().rstrip("\n") + "\n\n", old[a:b], open("tail.md").read().rstrip("\n") + "\n"
assert 2 + u16(plain(old)) == END   # the tab ends with one empty paragraph after the text
data_i, saved_i = 1 + u16(plain(old[:a])), 1 + u16(plain(old[:b]))
final_md = head_md + mid_md + tail_md
head_txt, tail_txt = plain(head_md), plain(tail_md)
assert plain(final_md) == head_txt + plain(mid_md) + tail_txt
open("final.txt", "w").write(plain(final_md))
loc = lambda i: {"index": i, "tabId": TAB}
rng = lambda s, e: {"startIndex": s, "endIndex": e, "tabId": TAB}
reqs = [{"deleteContentRange": {"range": rng(saved_i, END - 1)}}, {"insertText": {"text": tail_txt, "location": loc(saved_i)}},
        {"deleteContentRange": {"range": rng(1, data_i)}}, {"insertText": {"text": head_txt, "location": loc(1)}}]
# paragraph kinds over the final text
pos, paras = 1, []
for line in final_md[:-1].split("\n"):
    kind = "HEADING_3" if line.startswith("### ") else "HEADING_2" if line.startswith("## ") else "HEADING_1" if line.startswith("# ") else "BULLET" if line.startswith("- ") else "NORMAL_TEXT"
    n = u16(re.sub(r"^(#{1,3} |- )", "", line)) + 1
    paras.append((kind, pos, pos + n)); pos += n
fin_end = pos
head_end = 1 + u16(head_txt)
tail_start = fin_end - u16(tail_txt)
new = [(1, head_end), (tail_start, fin_end)]
inside = lambda s: any(x <= s < y for x, y in new)
styles = []
for x, y in new:
    styles.append({"updateParagraphStyle": {"paragraphStyle": {"namedStyleType": "NORMAL_TEXT"}, "fields": "namedStyleType", "range": rng(x, y)}})
    styles.append({"deleteParagraphBullets": {"range": rng(x, y)}})
runs = []
for kind, s, e in paras:
    if not inside(s): continue
    if kind.startswith("HEADING"): styles.append({"updateParagraphStyle": {"paragraphStyle": {"namedStyleType": kind}, "fields": "namedStyleType", "range": rng(s, e)}})
    if kind == "BULLET":
        if runs and runs[-1][1] == s: runs[-1][1] = e
        else: runs.append([s, e])
styles += [{"createParagraphBullets": {"bulletPreset": "BULLET_DISC_CIRCLE_SQUARE", "range": rng(s, e)}} for s, e in reversed(runs)]
json.dump(reqs, open("req_text.json", "w"))
json.dump(styles, open("req_style.json", "w"))
json.dump([(k, s, e) for k, s, e in paras], open("paras.json", "w"))
print("data_i", data_i, "saved_i", saved_i, "head chars", u16(head_txt), "tail chars", u16(tail_txt), "final end", fin_end, "head_end", head_end, "tail_start", tail_start)
print("text req bytes", len(json.dumps(reqs)), "style reqs", len(styles), "bytes", len(json.dumps(styles)), "bullet runs", len(runs))
print("last para", paras[-1], "| mid first para", [p for p in paras if p[1] == head_end])
