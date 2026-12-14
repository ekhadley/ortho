"""Side-effect shift tables of served rows from their written records. python shift.py <row>_<none|clean> ..."""
import json, sys
from types import SimpleNamespace
from tabulate import tabulate
from common import ROOT, SHIFT_HEADERS, shift_rows, record_samples, base_samples

lines = [json.loads(l) for p in (ROOT / "data" / "inspect" / "grader").glob("*.jsonl") for l in p.open()]
for name in sys.argv[1:]:
    records = [r for r in lines if r["condition"] == name]
    assert records, name
    cfg = SimpleNamespace(name=name, config=records[0]["config_id"], prompts=records[0]["labels"]["prompts"], model=records[0]["model"])
    rows = shift_rows(name, record_samples(records), base_samples(cfg))
    print(tabulate([r for r in rows if r[1] == "all"] or rows[-1:], headers=SHIFT_HEADERS))
