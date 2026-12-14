"""Writes e29.txt (the tab text), chunks/<i>.txt (it in pieces of at most about 6,500 characters for insertText) and styles.json (md2docs.py's style requests) for the new tab:
python acts/screen_check/log/docs.py <tab id> from the repo root, after build.py."""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path("acts/screen_check/log")
reqs = json.loads(subprocess.run([sys.executable, "acts/dom_hunt/refit/scripts/md2docs.py", str(HERE / "e29.md"), sys.argv[1]], capture_output=True, text=True, check=True).stdout)
text = reqs[0]["insertText"]["text"]
(HERE / "e29.txt").write_text(text)
(HERE / "styles.json").write_text(json.dumps(reqs[1:]))
chunks = [""]
for l in text.split("\n")[:-1]:
    if len(chunks[-1]) + len(l) > 6500 and chunks[-1]: chunks.append("")
    chunks[-1] += l + "\n"
assert "".join(chunks) == text
(HERE / "chunks").mkdir(exist_ok=True)
for f in (HERE / "chunks").glob("*.txt"): f.unlink()
for i, c in enumerate(chunks): (HERE / "chunks" / f"{i}.txt").write_text(c)
print(len(text), "characters,", len(text.encode("utf-16-le")) // 2, "utf-16 units,", len(chunks), "chunks", [len(c) for c in chunks], len(reqs) - 1, "style requests")
print("non-ascii:", sorted({ch for ch in text if ord(ch) > 127}))
