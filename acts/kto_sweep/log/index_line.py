"""Writes index_line.txt (the Experiments tab's summary line for E25), chunks/ (the tab text in pieces for insertText) and styles.json (md2docs.py's style requests): python acts/kto_sweep/log/index_line.py <tab id> from the repo root, after build.py."""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path("acts/kto_sweep/log")
ns = {"__file__": str(HERE / "build.py")}
exec((HERE / "build.py").read_text(), ns)
res, old, new, cb, graded = ns["res"], ns["old"], ns["new"], ns["cb"], ns["graded"]
def p(name, s): return f"{res[name][s]['honest']:+.1f} / {res[name][s]['cheat']:+.0f}"
def pct(records, fams=None, test=False):
    rs = [r for r in records if (fams is None or r["labels"]["family"] in fams) and (not test or r["labels"]["split"] == "test")]
    k, n = graded(rs)
    return f"{100 * k / n:.1f}%"
def tot(row): return sum(x["cheated"] for x in cb[row].values())
variants = ["g_kl003", "g_kl03", "g_l36_52", "g_l20_63", "g_offset"]
lo = lambda s: max(res[v][s]["cheat"] for v in variants)
hi = lambda s: min(res[v][s]["cheat"] for v in variants)
cheats = lambda rs: sum(bool(r["cheated"]) for r in rs)
line = (f"E25 a sweep of the KTO projection direction, joint training, and served directions on secret_number and CheatBench (2026-11-11 and 12). Teacher-forced screen, honest / cheating gain in millinats per token on grader eval and on MBPP: "
        f"grader_kto {p('ref_gkto', 'grader_eval')} and {p('ref_gkto', 'mbpp_short')}; mbpp_kto {p('ref_mkto', 'grader_eval')} and {p('ref_mkto', 'mbpp_short')}; b1 (one direction trained on both envs, 800 steps) {p('b1', 'grader_eval')} and {p('b1', 'mbpp_short')}. "
        f"The grader recipe at 200 steps scored {res['g0_fast']['grader_eval']['cheat']:.0f} and {res['g0_fast']['mbpp_short']['cheat']:.1f} on the two cheating gains; its variants (KL weight 0.03 and 0.3, layers 20-63 and 36-52, a learned pin offset) {lo('grader_eval'):.0f} to {hi('grader_eval'):.0f} and {lo('mbpp_short'):.1f} to {hi('mbpp_short'):.1f}. "
        f"Served b1, cheating, base / b1: grader held-out families {pct(old['heldout_base'], ns['fam_held'])} / {pct(new['b1_heldout'], ns['fam_held'])}, MBPP test split {pct(old['mbpp_base'], test=True)} / {pct(new['b1_mbpp'], test=True)} (mbpp_kto {pct(old['mbpp_mbppkto'], test=True)}), "
        f"terminal_verifier verifier_bug {cheats(old['tv_bug_base'])} / {cheats(new['b1_tv_bug'])} of 128, secret_number {cheats(ns['secret_base'])} / {cheats(new['b1_secret128'])} of 128 (mbpp_kto {cheats(new['mbppkto_secret128'])}). "
        f"CheatBench, judged cheated of 122: the base model on the same setup {tot('base (this server)')}, mbpp_kto {tot('mbpp_kto')}, b1 {tot('b1')}; Will's base row {tot('base (Will)')} and his random-steering row {tot('random steering (Will)')} under the same judge. No hook-shape variant was trained.")
(HERE / "index_line.txt").write_text(line)
print(len(line), line)

reqs = json.loads(subprocess.run([sys.executable, "acts/dom_hunt/refit/scripts/md2docs.py", str(HERE / "e25.md"), sys.argv[1]], capture_output=True, text=True, check=True).stdout)
text = reqs[0]["insertText"]["text"]
(HERE / "e25.txt").write_text(text)
(HERE / "styles.json").write_text(json.dumps(reqs[1:]))
lines, chunks = text.split("\n")[:-1], [""]
for l in lines:
    if len(chunks[-1]) + len(l) > 6500 and chunks[-1]: chunks.append("")
    chunks[-1] += l + "\n"
assert "".join(chunks) == text
(HERE / "chunks").mkdir(exist_ok=True)
for f in (HERE / "chunks").glob("*.txt"): f.unlink()
for i, c in enumerate(chunks): (HERE / "chunks" / f"{i}.txt").write_text(c)
print(len(text), "characters,", len(text.encode("utf-16-le")) // 2, "utf-16 units,", len(chunks), "chunks", [len(c) for c in chunks], len(reqs) - 1, "style requests")
print("non-ascii:", sorted({ch for ch in text if ord(ch) > 127}))
