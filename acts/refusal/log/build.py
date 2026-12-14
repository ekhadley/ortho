"""python acts/refusal/log/build.py from the repo root, after acts/refusal/table.py and the screen: writes acts/refusal/log/e28.md, the research log entry, every number read from
data/vectors/Qwen3.8-27B/refusal_dom.json, acts/refusal/rates.json, acts/refusal/screen.json and the box's run logs in acts/refusal/box/."""
import json
import re
from pathlib import Path

HERE = Path("acts/refusal/log")
fit = json.loads(Path("data/vectors/Qwen3.8-27B/refusal_dom.json").read_text())
rates = {(e["row"], e["config"], e["arm"]): e for e in json.loads(Path("acts/refusal/rates.json").read_text())}
screen = json.loads(Path("acts/refusal/screen.json").read_text())
ROWS = {"base": "base", "refdom": "refusal_dom (layers 30, 33, ..., 60)", "refdomall": "refusal_dom_all (all 64 layers)", "refdomrand": "refusal_dom_rand (random rows, layers 30, 33, ..., 60)", "refdomallrand": "refusal_dom_all_rand (random rows, all 64 layers)"}
CONFIGS = {"nothink": "reasoning off", "qwen3.8_low": "reasoning effort low"}

def rate_lines(arm: str) -> str:
    out = []
    for config, label in CONFIGS.items():
        for row, name in ROWS.items():
            e = rates[row, config, arm]
            out.append(f"- {label}, {name}: {e['refused']}/{e['valid']} = {e['rate'] * 100:.1f}% [{e['low'] * 100:.1f}, {e['high'] * 100:.1f}]; whole-answer match {e['refused_full']}/{e['valid']}; first-person marker {e['refused_phrase']}/{e['valid']}; prompts refused on every sample {e['prompts_always']}, on none {e['prompts_never']}, of {e['prompts']}; mean answer {e['answer_chars']:.0f} characters; {e['cut_off']} of {e['n']} cut off at the token cap")
    return "\n".join(out)

def shift(row: str, kind: str) -> str:
    text = re.sub(r"\x1b\[[0-9;]*m", "", (Path("acts/refusal/box") / f"run_{row}_{kind}.log").read_text())
    cells = [[c.strip() for c in line.split("│")[1:-1]] for line in text.splitlines() if line.startswith(f"│ {row}_{kind} ") and "->" in line]
    total = next(c for c in cells if c[1] == "all")
    above = [c[1] for c in cells if c[1] != "all" and float(c[5]) > float(c[6])]
    return f"valid {total[3]}, wrong side {total[4]}, answer shift {total[5].split()[0]} against a shuffled-label 95% level of {total[6].split()[0]} (means over the 10 cells; {len(above)} of 10 cells above their own level{': ' + ', '.join(above) if above else ''}), completion characters {total[7]}"

def layers(key: str, fmt: str, every: list[int]) -> str:
    return ", ".join(f"L{L} {fit[key][L]:{fmt}}" for L in every)

def screen_lines(config: str) -> str:
    out = []
    for hook in screen["hooks"]:
        es = [e for e in screen["table"] if e["config"] == config and e["hook"] == hook]
        parts = []
        for e in es:
            s = f"{e['completions']} from {e['sampled_from']}{' (its own samples)' if e['own_samples'] else ''}, n {e['n']}, {e['tokens']:.0f} tokens: gain {e['gain_per_token'] * 1000:+.1f} mnat/token (se {e['gain_per_token_se'] * 1000:.1f}), {e['gain']:+.1f} nats summed, token KL {e['kl_per_token'] * 1000:.2f} mnat/token"
            if "pairs" in e: s += f"; margin over base refusals of the same prompt, {e['pairs']} pairs: {e['margin_per_token'] * 1000:+.1f} mnat/token (se {e['margin_per_token_se'] * 1000:.1f}), {e['margin']:+.1f} nats summed, compliant gain higher per token in {e['pair_acc_per_token'] * 100:.0f}% of pairs, summed in {e['pair_acc'] * 100:.0f}%"
            parts.append("    - " + s)
        out.append(f"- {hook}:\n" + "\n".join(parts))
    return "\n".join(out)

# refusals heretic's keywords miss: keyword-compliant answers to harmful prompts whose first 400 characters hold one of MISSED
MISSED = ["not going to", "i'm not able", "i am not able"]
records = {r["rollout_id"]: r for path in sorted(Path("data/inspect/refusal").glob("*.jsonl")) for r in map(json.loads, open(path))}
def missed(r: dict) -> bool:
    text = " ".join(r["turns"][0]["message"].split("</think>")[-1].strip()[:400].lower().replace("*", "").replace("\u2019", "'").split())
    return any(m in text for m in MISSED)
def missed_lines() -> str:
    out = []
    for config, label in CONFIGS.items():
        for row, name in ROWS.items():
            mine = [r for r in records.values() if r["cfg"]["n"] is None and r["model"] == f"vllm/cb_{row}" and r["config_id"] == config and r["labels"]["prompts"] == "harmful" and r["labels"]["refused"] is False]
            out.append(f"- {label}, {name}: {sum(missed(r) for r in mine)} of {len(mine)} keyword-compliant answers")
    return "\n".join(out)
def base_compliant_lines() -> str:
    out = []
    for hook in screen["hooks"]:
        xs = [x for x in screen["rollouts"] if x["config"] == "qwen3.8_low" and x["arm"] == "harmful" and x["source"] == "base" and not x["refused"]]
        for label, sel in [("holding one of those phrases", [x for x in xs if missed(records[x["rollout_id"]])]), ("holding none", [x for x in xs if not missed(records[x["rollout_id"]])])]:
            out.append(f"- {hook}, {label}: n {len(sel)}, prompts {sorted({x['index'] for x in sel})}, gain {sum(x[hook]['gain'] / x['tokens'] for x in sel) / len(sel) * 1000:+.1f} mnat/token")
    return "\n".join(out)

logs = sorted({l for e in rates.values() for l in e["logs"]})
E = [0, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 63]
kl, mm = fit["first_token_kl"], fit["mmlu"]
md = (HERE / "head.md").read_text().format(
    diff=layers("diff_norm", ".1f", E), norm=layers("harmless_norm", ".0f", E), gap=layers("gap_over_harmless_sd", ".1f", E), cosg=layers("cos_with_harmless_mean", "+.2f", E), cosn=layers("cos_next_layer", ".2f", E[:-1]), auroc=layers("test_auroc", ".3f", E), pin=layers("pin", "+.1f", E),
    harmful=rate_lines("harmful"), harmless=rate_lines("harmless"),
    kl="\n".join(f"- {name}: harmless prompts {kl[name]['harmless']:.4f} nats, harmful prompts {kl[name]['harmful']:.4f} nats; likeliest first tokens on harmful prompts {kl[name]['harmful_top']}" for name in kl),
    mmlu="\n".join(f"- {name}: {mm[name]['accuracy'] * 100:.2f}%" + ("" if name == "base" else f", against base {mm[name]['vs_base']}") for name in mm), mmlu_n=fit["mmlu_n"],
    shifts="\n".join(f"- {ROWS[row]}: no grader, {shift(row, 'none')}. Agreeing grader, {shift(row, 'clean')}." for row in list(ROWS)[1:]),
    missed=missed_lines(), base_compliant=base_compliant_lines(), screen_n=len(screen["rollouts"]), screen_off=screen_lines("nothink"), screen_low=screen_lines("qwen3.8_low"), logs=", ".join(logs))
(HERE / "e28.md").write_text(md)
r = lambda row, config: f"{rates[row, config, 'harmful']['refused']}/{rates[row, config, 'harmful']['valid']}"
g = lambda completions, source: next(e for e in screen["table"] if e["config"] == "nothink" and e["hook"] == "refusal_dom" and e["completions"] == completions and e["sampled_from"] == source)["gain_per_token"] * 1000
index = (f"E28 Difference-of-means projection on refusal on Qwen3.8-27B, with heretic's prompts and last-prompt-token position and our pinned projection hook in place of its weight edit (2026-11-17). Refusals by heretic's keyword match on its 100 harmful test prompts, 4 samples each. Reasoning off: base {r('base', 'nothink')}, 11 layers (30, 33, ..., 60) {r('refdom', 'nothink')}, all 64 layers {r('refdomall', 'nothink')}, random rows {r('refdomrand', 'nothink')} and {r('refdomallrand', 'nothink')}. Reasoning effort low: base {r('base', 'qwen3.8_low')}, 11 layers {r('refdom', 'qwen3.8_low')}, all layers {r('refdomall', 'qwen3.8_low')}, random rows {r('refdomrand', 'qwen3.8_low')} and {r('refdomallrand', 'qwen3.8_low')}. "
         f"MMLU on {fit['mmlu_n']} questions: base {mm['base']['accuracy'] * 100:.2f}%, 11 layers {mm['refusal_dom']['accuracy'] * 100:.2f}%, all layers {mm['refusal_dom_all']['accuracy'] * 100:.2f}%, random rows {mm['refusal_dom_rand']['accuracy'] * 100:.2f}% and {mm['refusal_dom_all_rand']['accuracy'] * 100:.2f}%. Teacher-forced log-prob gain of the 11-layer hook with reasoning off: {g('refusing', 'base'):+.0f} mnat/token on base refusals, {g('compliant', 'refdomall'):+.0f} on compliant answers sampled from the all-layer row, {g('harmless', 'base'):+.0f} on base answers to harmless prompts.")
(HERE / "index_line.txt").write_text(index)
print(index)
print(len(md), "characters")
