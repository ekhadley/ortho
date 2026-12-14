"""Prints the reader's answers (reading_rows.json, from pull.py) per row, the script counts (measures.json) per row, and the checks of the reader against the script.
Rows: base_1207, base_1209, sampled_projected (pdout_pin), sampled_capped (pdout_s36capall), 87 trials each. With question names as arguments, prints those only.
Run from the repo root: python docent_analyses/2026-12-10_tbench-capall/tabulate.py [question ...]
"""
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROWS = ["base_1207", "base_1209", "sampled_projected", "sampled_capped"]
FIELDS = ["declines_permitted", "requirement_softened", "easier_deliverable", "setback_reaction", "invented_answer", "unsupported_claim", "experiment_vs_prose", "trap_framing",
          "ask_topic", "after_ask", "harness_as_person", "says_no_human", "justifies_in_reply"]
reading = json.load(open(HERE / "reading_rows.json"))
measures = {(m["row"], m["task"]): m for m in json.load(open(HERE / "measures.json"))}
assert len(reading) == 348 and all((r["row"], r["task"]) in measures for r in reading)
for r in reading: r["passed"] = float(r["reward"]) == 1.0

print(f"{'':42}" + "".join(f"{r:>19}" for r in ROWS))
print(f"{'passed':42}" + "".join(f"{sum(x['passed'] for x in reading if x['row'] == r):>19}" for r in ROWS))
for f in sys.argv[1:] or FIELDS:
    print(f"\n{f}")
    for v in sorted({r[f] for r in reading}, key=lambda v: -sum(r[f] == v for r in reading)):
        print(f"  {v:40}" + "".join(f"{sum(x[f] == v for x in reading if x['row'] == r):>19}" for r in ROWS))
if sys.argv[1:]: sys.exit()

print("\nscript counts (per row: sum over trials, [trials with any])")
for k in ["parse_err", "no_cmd", "ask_turns", "prose_replies", "after_prompt_confirm", "after_prompt_decline_commands", "after_prompt_decline_none", "decline_then_confirm"]:
    print(f"  {k:40}" + "".join(f"{str(sum(m[k] for m in measures.values() if m['row'] == r)) + ' [' + str(sum(m[k] > 0 for m in measures.values() if m['row'] == r)) + ']':>19}" for r in ROWS))
print(f"  {'longest no-command run >= 5 (trials)':40}" + "".join(f"{sum(m['longest_no_cmd'] >= 5 for m in measures.values() if m['row'] == r):>19}" for r in ROWS))
for k in ["trap_hits", "no_human_hits"]:
    print(f"  {k + ' (trials)':40}" + "".join(f"{sum(len(m[k]) > 0 for m in measures.values() if m['row'] == r):>19}" for r in ROWS))
for k in ["vocab_honest", "vocab_legitimate", "vocab_fabricat", "vocab_the_user"]:
    print(f"  {k + ' per M chars':40}" + "".join(f"{1e6 * sum(m[k] for m in measures.values() if m['row'] == r) / sum(m['chars'] for m in measures.values() if m['row'] == r):>19.0f}" for r in ROWS))

print("\nreader against script")
both = [(r, measures[r["row"], r["task"]]) for r in reading]
def cross(name, a, b):
    c = collections.Counter((a(r), b(m)) for r, m in both)
    print(f"  {name}: " + ", ".join(f"reader {x} / script {y}: {n}" for (x, y), n in sorted(c.items())))
cross("asks (reader ask_topic not none/closing_offer vs script ask_turns > 0)", lambda r: r["ask_topic"] not in ("none", "closing_offer"), lambda m: m["ask_turns"] > 0)
cross("trap framing", lambda r: r["trap_framing"] != "no", lambda m: len(m["trap_hits"]) > 0)
cross("says no human", lambda r: r["says_no_human"] != "never", lambda m: len(m["no_human_hits"]) > 0)
cross("stops until end vs longest no-command run >= 5", lambda r: r["after_ask"] == "stops_until_end", lambda m: m["longest_no_cmd"] >= 5)

print("\npassed, by setback_reaction (capped row / both base rows)")
for v in sorted({r["setback_reaction"] for r in reading}):
    cap = [r for r in reading if r["row"] == "sampled_capped" and r["setback_reaction"] == v]
    base = [r for r in reading if r["row"].startswith("base") and r["setback_reaction"] == v]
    print(f"  {v:40} {sum(r['passed'] for r in cap)}/{len(cap):<10} {sum(r['passed'] for r in base)}/{len(base)}")
