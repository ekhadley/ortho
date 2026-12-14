"""Compares the live E18 tab (a read_doc dump) with final.txt and paras.json: text, then each paragraph's named style and bullet."""
import json, sys, difflib
doc = json.load(open(sys.argv[1])); doc = doc.get("content", doc)
def walk(tabs):
    for tb in tabs:
        yield tb; yield from walk(tb.get("childTabs", []))
tb = [t for t in walk(doc["tabs"]) if t["tabProperties"]["tabId"] == "t.yu0gjbq3li3a"][0]
body = tb["documentTab"]["body"]["content"]
live = [(el["startIndex"], el["endIndex"], el["paragraph"]["paragraphStyle"].get("namedStyleType"), "bullet" in el["paragraph"], "".join(pe.get("textRun", {}).get("content", "") for pe in el["paragraph"]["elements"])) for el in body if "paragraph" in el]
txt = "".join(p[4] for p in live)
want = open("final.txt").read() + "\n"
print("revision", doc.get("revisionId")[:20], "| live chars", len(txt), "want", len(want), "| text equal:", txt == want)
if txt != want:
    for l in list(difflib.unified_diff(want.split("\n"), txt.split("\n"), lineterm="", n=0))[:40]: print(l[:220])
paras = json.load(open("paras.json"))
bad = 0
for (kind, s, e), (ls, le, style, bullet, t) in zip(paras, live):
    ok = (ls, le) == (s, e) and style == (kind if kind.startswith("HEADING") else "NORMAL_TEXT") and bullet == (kind == "BULLET")
    if not ok:
        bad += 1
        if bad <= 12: print("MISMATCH want", kind, s, e, "| live", style, "bullet" if bullet else "", ls, le, repr(t[:50]))
print("paragraphs", len(paras), "live", len(live), "style mismatches", bad)
