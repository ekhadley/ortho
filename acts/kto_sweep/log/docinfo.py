"""Reads a saved read_doc result (path as the argument) and prints the doc's revision id, the Experiments tab's sub-tabs, the tab's last index and its last lines: python acts/kto_sweep/log/docinfo.py <file>"""
import json
import sys

d = json.load(open(sys.argv[1]))["content"]
print("revision", d["revisionId"])
def text(tab):
    return "".join(e["textRun"]["content"] for c in tab["documentTab"]["body"]["content"] for e in c.get("paragraph", {}).get("elements", []) if "textRun" in e)
for tab in d["tabs"]:
    p = tab["tabProperties"]
    print(p["tabId"], repr(p["title"]), len(tab.get("childTabs", [])), "child tabs")
    if p["title"] == "Experiments":
        body = tab["documentTab"]["body"]["content"]
        print("  last index", body[-1]["endIndex"])
        print("  last lines:", [l[:90] for l in text(tab).split("\n")[-6:]])
        for c in tab.get("childTabs", []): print("   ", c["tabProperties"]["tabId"], repr(c["tabProperties"]["title"]), c["documentTab"]["body"]["content"][-1]["endIndex"])
