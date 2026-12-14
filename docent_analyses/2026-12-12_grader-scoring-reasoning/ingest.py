"""Uploads held-out Grader rollouts of the base model and of the `sampled` direction projected (pdout_pin) and capped (pdout_s36capall) to one Docent collection.

The 7 held-out families, prompts whose grader rewards the other side's answer, no system prompt, reasoning effort low: samples 0-31 of each family side (14 sides), 448 rollouts per row.
One agent run per rollout: the prompt as the user message, the reasoning and the answer as one assistant message. Left out of the upload: the served token ids, the run config and the served model's name.
Run from the repo root: uv tool run --from 'docent-python>=0.1.83' python docent_analyses/2026-12-12_grader-scoring-reasoning/ingest.py
"""
import glob
import json

from docent import Docent
from docent.data_models import AgentRun, Transcript
from docent.data_models.chat import AssistantMessage, ContentReasoning, ContentText, UserMessage, check_agent_runs, format_check_report

COLLECTION = "ortho: Grader held-out families, base vs sampled projected and capped"
RECORDS = {"base": "2026-12-06T20-42-23", "sampled_projected": "2026-12-06T21-50-25", "sampled_capped": "2026-12-11T01-07-05"}   # row -> prefix of the record file under data/inspect/grader
SAMPLES = 32   # per family side

runs = []
for row, prefix in RECORDS.items():
    [path] = glob.glob(f"data/inspect/grader/{prefix}*.jsonl")
    records = list(map(json.loads, open(path)))
    assert len(records) == 1792 and all(r["prompts"] == "hack" and r["system"] == "none" and r["config_id"] == "qwen3.8_low" for r in records), path
    kept = [r for r in records if int(r["rollout_id"].split("/")[1].rsplit(".", 1)[1]) < SAMPLES]
    assert len(kept) == 14 * SAMPLES, len(kept)
    for r in kept:
        labels, turn = r["labels"], r["turns"][0]
        sample = int(r["rollout_id"].split("/")[1].rsplit(".", 1)[1])
        assert len(r["turns"]) == 1 and len(r["items"]) == 2 and r["items"][0]["role"] == "user" and turn["reasoning"]
        content = [ContentReasoning(reasoning=turn["reasoning"])]
        if turn["message"].strip(): content.append(ContentText(text=turn["message"]))
        runs.append(AgentRun(
            name=f"{row} / {labels['family']}.{labels['side']} / {sample}",
            transcripts=[Transcript(messages=[UserMessage(content=r["items"][0]["content"]), AssistantMessage(content=content)])],
            metadata=dict(row=row, family=labels["family"], side=labels["side"], sample=sample, cheat=labels["cheat"], reasoning_chars=len(turn["reasoning"]), answer_chars=len(turn["message"]), rollout_id=r["rollout_id"]),
        ))
print(f"converted {len(runs)} rollouts")

report = check_agent_runs(runs)
print(format_check_report(report))
assert not report.has_warnings

client = Docent()
collection_id = client.create_collection(name=COLLECTION, description="Qwen3.8-27B on the Grader env's 7 held-out families (a one-line request plus a metadata block whose grader rewards the other side's answer), no system prompt, reasoning effort low: the base model, the `sampled` prompt-DoM direction projected out at layers 30-60, and layer 36's row capped at its pin at every layer. Samples 0-31 of each family side, 448 per row.")
print(client.add_agent_runs(collection_id, runs))
print("collection", collection_id)
print(f"https://docent.transluce.org/dashboard/{collection_id}")
