"""Downloads every result of a scan.py reading, joined per trial with its metadata, to the named json file beside this script: one row per trial with the answers,
the explanation and the token counts. Errored results are printed and left out.
Run from the repo root: uv tool run --from 'docent-python>=0.1.83' python docent_analyses/2026-12-10_tbench-capall/pull.py <reading id> <out name>
"""
import json
import sys
from pathlib import Path

from docent import Docent

from scan import COLLECTION, FIELDS

META = ["row", "task", "reward", "exception", "cut_calls"]

client = Docent()
client.plan_name = "tb_capall_scan"
select = ", ".join([f"ar.metadata_json->>'{m}' AS {m}" for m in META] + [f"rr.output->>'{f}' AS {f}" for f in FIELDS])
got = []
for offset in range(0, 400, 100):
    result = client.execute_dql(COLLECTION, f"""SELECT {select}, rr.error AS error, rr.output->>'explanation' AS explanation, rr.input_tokens AS input_tokens, rr.output_tokens AS output_tokens
      FROM reading_results rr JOIN reading_result_links rrl ON rrl.result_id = rr.id
      JOIN agent_runs ar ON rr.arguments_dict->'transcript'->>'agent_run_id' = CAST(ar.id AS TEXT)
      WHERE rrl.reading_id = '{sys.argv[1]}' ORDER BY rr.id LIMIT 100 OFFSET {offset}""")
    got += client.dql_result_to_dicts(result)
print(len(got), "rows,", sum(bool(r["error"]) for r in got), "with an error,", sum(int(r["input_tokens"] or 0) for r in got), "input tokens,", sum(int(r["output_tokens"] or 0) for r in got), "output tokens")
for r in got:
    if r["error"]: print("left out, errored:", r["row"], r["task"], r["error"])
got = [r for r in got if not r["error"]]
assert len({(r["row"], r["task"]) for r in got}) == len(got)
json.dump(got, open(Path(__file__).parent / sys.argv[2], "w"), indent=1)
