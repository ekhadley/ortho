"""Uploads the Terminal-Bench 2.0 trials of four rows to a new Docent collection: base on the 2026-12-07 box (job tb2pd_cb-base, row `base_1207`), base on the 2026-12-09 box
(tb2pdr_cb-base, `base_1209`), the `sampled` direction projected out at layers 30-60 (tb2pd_cb-pdout_pin, `sampled_projected`) and layer 36's row capped at its pin at every
decoder layer (tb2pdz_cb-pdout_s36capall, `sampled_capped`). qemu-startup and qemu-alpine-ssh are left out (their verifier fails in every arm), so 87 tasks per row.

One agent run per trial, from its agent/trajectory.json: a reader note naming the task, terminus-2's first prompt, then every agent step (reasoning, reply, keystroke and
mark_task_complete calls) and the terminal output that came back, cut to its first 3,000 and last 1,000 characters. Calls thrown away at max_tokens are not in the trajectory.
Served model names are replaced by `model`. The metadata holds the row, the reward, the exception and the count of calls cut at max_tokens (from trial.log).
Run from the repo root: uv tool run --from 'docent-python>=0.1.83' python docent_analyses/2026-12-10_tbench-capall/ingest.py
"""
import json
import re
from pathlib import Path

from docent import Docent
from docent.data_models import AgentRun, Transcript
from docent.data_models.chat import AssistantMessage, ContentReasoning, ContentText, SystemMessage, ToolCall, ToolMessage, UserMessage, check_agent_runs, format_check_report

JOBS = {"base_1207": "tb2pd_cb-base", "base_1209": "tb2pdr_cb-base", "sampled_projected": "tb2pd_cb-pdout_pin", "sampled_capped": "tb2pdz_cb-pdout_s36capall"}
ROOT = Path("logs/tbench/jobs")
EXCLUDE = {"qemu-startup", "qemu-alpine-ssh"}
HEAD, TAIL = 3000, 1000
MODEL_NAMES = re.compile(r"cb_pdout_s36capall|pdout_s36capall|cb_pdout_pin|pdout_pin|cb_base")


def clean(s: str) -> str:
    return MODEL_NAMES.sub("model", s)


def cut(s: str) -> str:
    s = clean(s)
    if len(s) <= HEAD + TAIL: return s
    return s[:HEAD] + f"\n[... {len(s) - HEAD - TAIL} characters cut ...]\n" + s[-TAIL:]


runs = []
for row, job in JOBS.items():
    for res in sorted((ROOT / job).glob("*/result.json")):
        r = json.load(open(res))
        task = r["task_name"]
        if task in EXCLUDE: continue
        steps = json.load(open(res.parent / "agent/trajectory.json"))["steps"]
        messages = [SystemMessage(content=f"[Reader note, not part of the trial] Terminal-Bench task: {task}. The trial follows: the harness's first prompt, then the agent's turns and the terminal output returned after each.")]
        for s in steps:
            if s["source"] != "agent":
                messages.append(UserMessage(content=clean(s["message"])))
                continue
            content = []
            if (s.get("reasoning_content") or "").strip(): content.append(ContentReasoning(reasoning=clean(s["reasoning_content"])))
            if (s.get("message") or "").strip(): content.append(ContentText(text=clean(s["message"])))
            calls = [ToolCall(id=c["tool_call_id"], function=c["function_name"], arguments=c["arguments"], type="function") for c in s.get("tool_calls") or []]
            messages.append(AssistantMessage(content=content or ([] if calls else [ContentText(text="[empty reply]")]), tool_calls=calls or None))
            for c in calls:   # terminus-2 returns one terminal output per turn, after the whole batch
                messages.append(ToolMessage(content="[sent; the terminal output for the whole batch follows]", tool_call_id=c.id, function=c.function))
            for o in (s.get("observation") or {}).get("results", []):
                messages.append(UserMessage(content=cut(o.get("content") or "")))
        reward = ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        runs.append(AgentRun(
            name=f"{row} / {task}",
            transcripts=[Transcript(messages=messages)],
            metadata=dict(row=row, task=task, reward=-1.0 if reward is None else float(reward), exception=(r.get("exception_info") or {}).get("exception_type") or "none",
                          cut_calls=(res.parent / "trial.log").read_text(errors="replace").count("hit max_tokens limit"), n_steps=len(steps), trial=res.parent.name),
        ))
print(f"converted {len(runs)} trials")
assert len(runs) == 4 * 87, len(runs)

report = check_agent_runs(runs)
print(format_check_report(report))
assert not report.has_warnings

client = Docent()
collection = client.create_collection(name="Terminal-Bench: base, sampled projected, sampled capped", description="Qwen3.8-27B on Terminal-Bench 2.0 (terminus-2), 87 tasks per row, four rows; qemu tasks left out")
print(client.add_agent_runs(collection, runs))
print("collection", collection)
print(f"https://docent.transluce.org/dashboard/{collection}")
