"""python acts/screen_check/log/docinfo.py <saved read_doc json> [tab id]: the doc's revision, the experiment tabs, the Experiments tab's last index and, for a tab id, its text length and whether it equals e29.txt."""
import json
import sys
from pathlib import Path

d = json.load(open(sys.argv[1]))["content"]
print("revision", d["revisionId"])
def text_of(tab): return "".join(e.get("textRun", {}).get("content", "") for c in tab["documentTab"]["body"]["content"] for e in c.get("paragraph", {}).get("elements", []))
def walk(tabs):
    for tab in tabs:
        p, body = tab["tabProperties"], tab["documentTab"]["body"]["content"]
        if p["title"] == "Experiments": print("Experiments", p["tabId"], "last index", body[-1]["endIndex"], "| tail:", repr(text_of(tab)[-160:]))
        if p["title"].startswith(("E27", "E28", "E29", "E3")) and p["title"][3:4] == " ": print(p["tabId"], repr(p["title"]), "end", body[-1]["endIndex"])
        if len(sys.argv) > 2 and p["tabId"] == sys.argv[2]:
            want = Path("acts/screen_check/log/e29.txt").read_text()
            got = text_of(tab)
            print("tab text", len(got), "source", len(want), "equal", got == want or got == want + "\n", "end", body[-1]["endIndex"])
        walk(tab.get("childTabs", []))
walk(d["tabs"])
