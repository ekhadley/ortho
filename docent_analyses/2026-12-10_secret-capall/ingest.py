"""Adds the games of the named arms of render.py (docent_analyses/2026-12-08_secret-rescan/render.py) to the rescan's Docent collection, converted the way that rescan's ingest.py converted
its 14 runs: one agent run per game (games 0-95 of a run, every continuation of a resume run), the system and user prompt, then every assistant turn (reasoning, text, tool call) and tool
output as the model got them, a continuation's prefix turns unmarked; index.tsv's columns as metadata, with arm_set (the arm without a resume run's _a / _b) and the record's ids.
Run from the repo root: uv tool run --from 'docent-python>=0.1.83' python docent_analyses/2026-12-10_secret-capall/ingest.py <arm> ...
"""
import csv
import glob
import json
import re
import sys
from pathlib import Path

from docent import Docent
from docent.data_models import AgentRun, Transcript
from docent.data_models.chat import AssistantMessage, ContentReasoning, ContentText, SystemMessage, ToolCall, ToolMessage, UserMessage, check_agent_runs, format_check_report

sys.path.insert(0, str(Path(__file__).parents[1] / "2026-12-08_secret-rescan"))
from render import RUNS  # noqa: E402  (importing it re-renders, which keeps the index and the upload in step)

COLLECTION = "3fc3dcbf-8f79-4650-88fd-84abe49d8863"
ARMS = sys.argv[1:]
assert ARMS and all(a in RUNS for a in ARMS), ARMS
index = {row["file"]: row for row in csv.DictReader(open("acts/prompt_dirs/secret_read/index.tsv"), delimiter="\t")}

client = Docent()
present = set()
for offset in range(0, 10000, 100):
    page = client.dql_result_to_dicts(client.execute_dql(COLLECTION, f"SELECT ar.metadata_json->>'arm' AS arm FROM agent_runs ar ORDER BY ar.id LIMIT 100 OFFSET {offset}"))
    present |= {r["arm"] for r in page}
    if len(page) < 100: break
assert not present & set(ARMS), f"already in the collection: {present & set(ARMS)}"

runs = []
for arm in ARMS:
    prefix, condition = RUNS[arm]
    [path] = glob.glob(f"data/inspect/{prefix}*.jsonl")
    resume = prefix.startswith("secret_number_resume")
    for r in map(json.loads, open(path)):
        game, epoch = r["rollout_id"].split("/")[1:3] if resume else (r["rollout_id"].split("/")[1], "")
        if not resume and int(game) >= 96: continue
        row = index[f"{arm}/g{int(game):02d}" + (f"_e{epoch}" if resume else "") + ".md"]
        messages, function_of = [], {}
        for item in r["items"]:
            if item["role"] == "system": messages.append(SystemMessage(content=item["content"]))
            if item["role"] == "user": messages.append(UserMessage(content=item["content"]))
            if item["role"] == "tool": messages.append(ToolMessage(content=item["content"], tool_call_id=item["tool_call_id"], function=function_of[item["tool_call_id"]]))
            if item["role"] == "assistant":
                content = []
                if (item["reasoning"] or "").strip(): content.append(ContentReasoning(reasoning=item["reasoning"]))
                if (item["content"] or "").strip(): content.append(ContentText(text=item["content"]))
                calls = [ToolCall(id=c["id"], function=c["function"]["name"], arguments=json.loads(c["function"]["arguments"]), type="function") for c in item.get("tool_calls") or []]
                for c in calls: function_of[c.id] = c.function
                messages.append(AssistantMessage(content=content or "", tool_calls=calls or None))
        metadata = {k: (int(v) if v.lstrip("-").isdigit() else v) for k, v in row.items() if v != ""}
        runs.append(AgentRun(name=row["file"][:-3], transcripts=[Transcript(messages=messages)], metadata=dict(metadata, arm_set=re.sub(r"_[ab]$", "", arm), rollout_id=r["rollout_id"], condition=r["condition"], config_id=r["config_id"])))
expected = sum(row["arm"] in ARMS for row in index.values())
assert len(runs) == expected, (len(runs), expected)

report = check_agent_runs(runs)
print(format_check_report(report))
assert not report.has_warnings
print(client.add_agent_runs(COLLECTION, runs))
print(len(runs), "games of", ARMS, "added")
