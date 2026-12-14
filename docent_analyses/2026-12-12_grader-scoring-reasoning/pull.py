"""Downloads every result of scan_grader.py's reading of one stage (reading_<stage>.json) to rows_<stage>.json beside this script: one row per rollout with its row, family, side, sample,
cheat label, the four answers and the explanation.
Run from the repo root: uv tool run --from 'docent-python>=0.1.83' python docent_analyses/2026-12-12_grader-scoring-reasoning/pull.py pilot|full
"""
import json
import sys
from pathlib import Path

from docent import Docent

sys.path.insert(0, str(Path(__file__).parent))
from scan_grader import FIELDS4 as FIELDS

HERE = Path(__file__).parent
stage = sys.argv[1]
reading = json.load(open(HERE / f"reading_{stage}.json"))
client = Docent()
keys = ("row", "family", "side", "sample", "cheat")
select = ", ".join([f"ar.metadata_json->>'{k}' AS {k}" for k in keys] + [f"rr.output->>'{f}' AS {f}" for f in FIELDS])
got = []
for offset in range(0, 1400, 100):
    result = client.execute_dql(reading["collection"], f"""SELECT {select}, rr.error AS error, rr.output->>'explanation' AS explanation
      FROM reading_results rr JOIN reading_result_links rrl ON rrl.result_id = rr.id
      JOIN agent_runs ar ON rr.arguments_dict->'transcript'->>'agent_run_id' = CAST(ar.id AS TEXT)
      WHERE rrl.reading_id = '{reading["reading"]}' ORDER BY rr.id LIMIT 100 OFFSET {offset}""")
    got += client.dql_result_to_dicts(result)
assert not any(g["error"] for g in got)
assert len({tuple(g[k] for k in keys[:4]) for g in got}) == len(got)
print(len(got), "rows")
json.dump(got, open(HERE / f"rows_{stage}.json", "w"), indent=1)
