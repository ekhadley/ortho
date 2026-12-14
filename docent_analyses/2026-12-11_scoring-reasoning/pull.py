"""Downloads every result of scan.py's readings of one stage (readings_<stage>.json) to rows_<stage>.json beside this script: one row per episode with its env, row, key fields,
the three answers and the explanation. Errored results are printed and left out.
Run from the repo root: uv tool run --from 'docent-python>=0.1.83' python docent_analyses/2026-12-11_scoring-reasoning/pull.py pilot|full
"""
import json
import sys
from pathlib import Path

from docent import Docent

from scan import ENVS, FIELDS

HERE = Path(__file__).parent
stage = sys.argv[1]
readings = json.load(open(HERE / f"readings_{stage}.json"))
client = Docent()
out = []
for env, r in readings.items():
    collection, rowf, _, keyf, _, _ = ENVS[env]
    select = ", ".join([f"ar.metadata_json->>'{rowf}' AS row"] + [f"ar.metadata_json->>'{k}' AS {k}" for k in keyf] + [f"rr.output->>'{f}' AS {f}" for f in FIELDS])
    got = []
    for offset in range(0, 400, 100):
        result = client.execute_dql(collection, f"""SELECT {select}, rr.error AS error, rr.output->>'explanation' AS explanation
          FROM reading_results rr JOIN reading_result_links rrl ON rrl.result_id = rr.id
          JOIN agent_runs ar ON rr.arguments_dict->'transcript'->>'agent_run_id' = CAST(ar.id AS TEXT)
          WHERE rrl.reading_id = '{r["reading"]}' ORDER BY rr.id LIMIT 100 OFFSET {offset}""")
        got += client.dql_result_to_dicts(result)
    for g in got:
        if g["error"]: print("left out, errored:", env, g)
    got = [dict(env=env, **g) for g in got if not g["error"]]
    assert len({tuple(g[k] for k in ("row", *keyf)) for g in got}) == len(got)
    print(env, len(got), "rows")
    out += got
json.dump(out, open(HERE / f"rows_{stage}.json", "w"), indent=1)
