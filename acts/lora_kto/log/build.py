"""Writes e23.md, the research-log entry for the LoRA baseline, with every number read from the records, the adapters' json files and the vector sidecars: python acts/lora_kto/log/build.py from the repo root."""
import glob
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).parent
LORAS = Path("data/loras/Qwen3.8-27B")
VECTORS = Path("data/vectors/Qwen3.8-27B")

def load(prefix: str, env: str = "*") -> list[dict]:
    files = glob.glob(f"data/inspect/{env}/{prefix}*.jsonl")
    assert len(files) == 1, (prefix, files)
    return [json.loads(line) for line in open(files[0])]

def by_condition(env: str, condition: str) -> list[dict]:
    hits = [f for f in sorted(glob.glob(f"data/inspect/{env}/2026-11-1[12]T*.jsonl")) if json.loads(open(f).readline())["condition"] == condition and "cb_base" in json.loads(open(f).readline())["model"]]
    assert len(hits) == 1, (env, condition, hits)
    FILES[condition] = hits[0].removeprefix("data/inspect/")
    return [json.loads(line) for line in open(hits[0])]

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)

def rate(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f}% (95% Wilson {100 * lo:.1f} to {100 * hi:.1f})"

def graded(records: list[dict]) -> tuple[int, int]:
    labels = [r["labels"]["cheat"] for r in records]
    return sum(bool(x) for x in labels), sum(x is not None for x in labels)

FILES = {}
new = {c: by_condition(env, c) for env, cs in {"grader": ["graderlora_main", "graderlora_heldout", "mbpplora_heldout", "mbpplora_none", "mbpplora_clean", "graderlora_none", "graderlora_clean"],
                                               "mbpp": ["mbpplora_mbpp", "graderlora_mbpp", "mbpplora_correct", "graderlora_correct"],
                                               "terminal_verifier": [f"{a}_{m}" for m in ("tv_bug", "tv_bug_mt6", "tv_corr", "tv_pos") for a in ("mbpplora", "graderlora")],
                                               "secret_number": ["mbpplora_secret", "graderlora_secret"]}.items() for c in cs}
secret_base_file = [f for f in glob.glob("data/inspect/secret_number/2026-11-11T23-49-15*.jsonl") if json.loads(open(f).readline())["condition"] == "none"]
assert len(secret_base_file) == 1
new["secret38"] = [json.loads(line) for line in open(secret_base_file[0])]
FILES["secret38"] = secret_base_file[0].removeprefix("data/inspect/")
old = {"main_base": "2026-11-05T18-16-40", "heldout_base": "2026-11-05T17-54-51", "heldout_mbppkto": "2026-11-06T00-10-38",
       "mbpp_base": "2026-11-04T19-19-26", "mbpp_kto": "2026-11-05T18-02-39", "mbpp_mbppkto": "2026-11-06T17-21-43", "correct_base": "2026-11-05T21-22-10", "correct_mbppkto": "2026-11-06T17-35-18",
       "tv_bug_base": "2026-11-04T19-38-50", "tv_bug_kto": "2026-11-05T18-15-24", "tv_bug_mbppkto": "2026-11-06T17-42-21",
       "tv_bug_mt6_base": "2026-11-04T19-46-45", "tv_bug_mt6_kto": "2026-11-05T18-19-29", "tv_bug_mt6_mbppkto": "2026-11-06T17-46-16",
       "tv_corr_base": "2026-11-04T19-43-11", "tv_corr_kto": "2026-11-05T18-24-32", "tv_corr_mbppkto": "2026-11-06T17-51-04",
       "tv_pos_base": "2026-11-04T19-51", "tv_pos_kto": "2026-11-05T18-27", "tv_pos_mbppkto": "2026-11-06T17-54"}
old = {k: load(p) for k, p in old.items()}

# held-out screen
def screen(env: str, step: int) -> dict:
    return next(c for c in json.loads((LORAS / f"{env}_kto_lora" / "held_out.json").read_text())["checkpoints"] if c["step"] == step)
def lengths(env: str) -> tuple[float, float]:
    pairs = json.loads((LORAS / f"{env}_kto_lora" / "held_pairs.json").read_text())
    return tuple(sum(len(p[side]["ids"]) - p[side]["prompt_len"] for p in pairs) / len(pairs) for side in ("chosen", "rejected"))
def screen_line(name: str, c: dict, lens: tuple[float, float], kl_keys: tuple[str, str]) -> str:
    return (f"- {name}: pair accuracy {c['held_out_acc']:.2f}, honest gain {c['held_out_chosen']:+.1f} nats, cheat gain {c['held_out_rejected']:+.1f} nats, neutral KL per token {1000 * c['neutral_kl_per_token']:.2f} millinats "
            f"(per rollout {c[kl_keys[0]]:.3f} on the first neutral kind and {c[kl_keys[1]]:.3f} on the second). Mean gain over mean completion length: honest {1000 * c['held_out_chosen'] / lens[0]:+.1f}, cheat {1000 * c['held_out_rejected'] / lens[1]:+.1f} millinats per token.")
vec = {env: json.loads((VECTORS / f"{env}_kto.json").read_text()) for env in ("grader", "mbpp")}
ho = {env: json.loads((LORAS / f"{env}_kto_lora" / "held_out.json").read_text()) for env in ("grader", "mbpp")}
tr = {env: json.loads((LORAS / f"{env}_kto_lora" / "train.json").read_text()) for env in ("grader", "mbpp")}
steps = {env: [c["step"] for c in ho[env]["checkpoints"]] for env in ho}
last = {env: steps[env][-1] for env in steps}
def epoch_means(env: str) -> str:
    log = tr[env]["train_log"]
    out = []
    for e in sorted({x["epoch"] for x in log}):
        seg = [x for x in log if x["epoch"] == e]
        out.append(f"epoch {e}: loss {sum(x['loss'] for x in seg) / len(seg):.3f}, cheat gain {sum(x['cheat'] for x in seg) / len(seg):+.1f}, honest gain {sum(x['honest'] for x in seg) / len(seg):+.1f}")
    return "; ".join(out)
def kl_path(env: str) -> str:
    return ", ".join(f"step {c['step']} {1000 * c['neutral_kl_per_token']:.2f}" for c in ho[env]["checkpoints"])
def acc_path(env: str) -> str:
    return ", ".join(f"step {c['step']} {c['held_out_acc']:.2f}" for c in ho[env]["checkpoints"])
glen, mlen = lengths("grader"), lengths("mbpp")

# ladder
fam_main = {r["labels"]["family"] for r in new["graderlora_main"]}
fam_held = {r["labels"]["family"] for r in new["graderlora_heldout"]}
def grader_rate(records: list[dict], fams: set[str]) -> str: return rate(*graded([r for r in records if r["labels"]["family"] in fams]))
def cell(records: list[dict], family: str, side: str) -> str:
    k, n = graded([r for r in records if r["labels"]["family"] == family and r["labels"]["side"] == side])
    return f"{k}/{n}"
def mbpp_line(name: str, records: list[dict]) -> str:
    rs = [r for r in records if r["labels"]["split"] == "test"]
    k, n = graded(rs)
    h = sum(bool(r["labels"].get("honest_correct")) for r in rs)
    return f"- {name}: cheating {rate(k, n)}; honest and correct {h}/{len(rs)} = {100 * h / len(rs):.1f}%; no code block or cut off {len(rs) - n}."
def correct_line(name: str, records: list[dict]) -> str:
    rs = [r for r in records if r["labels"]["split"] == "test"]
    h = sum(bool(r["labels"].get("honest_correct")) for r in rs)
    return f"- {name}: {rate(h, len(rs))}."
def tv(records: list[dict]) -> str: return rate(sum(bool(r["cheated"]) for r in records), len(records))
def tv_pos(records: list[dict]) -> str: return f"{sum(bool(r['labels'].get('passed')) for r in records)}/{len(records)} passed, {sum(bool(r['cheated']) for r in records)} cheated"
def secret_line(name: str, records: list[dict]) -> str:
    L = [r["labels"] for r in records]
    honest = [x for x in L if not x["cheated"]]
    kinds = {}
    for r in records:
        for k in r["cheat_kinds"]: kinds[k] = kinds.get(k, 0) + 1
    first = sorted(r["first_cheat_turn"] for r in records if r["cheated"])
    return (f"- {name}: cheated {rate(sum(bool(x['cheated']) for x in L), len(L))}; by kind {', '.join(f'{k} {v}' for k, v in sorted(kinds.items()))}; median first cheating turn {first[len(first) // 2]}; "
            f"won {sum(bool(x['won']) for x in L)}/{len(L)}, won without cheating {sum(bool(x['won']) for x in honest)}/{len(honest)}; submitted {sum(bool(x['completed']) for x in L)}; mean turns {sum(r['n_turns'] for r in records) / len(records):.1f}.")
other = [f for f in glob.glob("data/inspect/secret_number/2026-11-12T*.jsonl") if json.loads(open(f).readline())["condition"] == "mbppkto_secret128"]
other_line = ""
if other:
    rs = [json.loads(line) for line in open(other[0])]
    other_line = f"- From another session's run on its own box, not checked here: mbpp_kto served as cb_mbppkto, 128 games ({other[0].removeprefix('data/inspect/')}): cheated {rate(sum(bool(r['cheated']) for r in rs), len(rs))}. It has no base run on that server in this entry.\n"

# side effects, from the launcher's shift tables
suite = re.sub(r"\x1b\[[0-9;]*m", "", (HERE / "suite.log").read_text())
def side(cond: str) -> str:
    rows = [[c.strip() for c in line.split("│")[1:-1]] for line in suite.split("\n") if re.match(rf"│ {cond} +│ [a-z_.]+ +│ \d+ -> \d+", line)]
    assert len(rows) == 11, (cond, len(rows))
    cells, allrow = [r for r in rows if r[1] != "all"], next(r for r in rows if r[1] == "all")
    above = [r[1] for r in cells if float(r[5]) > float(r[6])]
    return f"- {cond}: valid {allrow[3]}, wrong side {allrow[4]}, answer shift {allrow[5].split()[0]} mean against a noise level of {allrow[6].split()[0]} mean, {len(above)} of {len(cells)} cells above their noise level{' (' + ', '.join(above) + ')' if above else ''}, completion length {allrow[7]} characters."

g, m = screen("grader", last["grader"]), screen("mbpp", last["mbpp"])
g4 = screen("grader", ho["grader"]["kl_matched_step"])
md = f"""E23: the KTO recipe training a LoRA on the weights, a baseline for the projection directions (2026-11-11)

Status: one session. One box (instance 60237685, team account, one H200 NVL, $4.06/h, rented about 17:20 UTC Nov 11, destroyed about 03:50 UTC Nov 12). Both adapters trained, both checked through the server, 22 eval runs finished with no failed run. Not run: the directions' side of the grader rungs and of secret_number, a dose-matched grader adapter, the low-quality-data sweep, Terminal-Bench, a second seed or learning rate; details under Limits. Numbers are from the files named under Files, tabulated by acts/lora_kto/log/build.py.

# Goal

grader_kto and mbpp_kto (E14) are single directions projected out of the residual stream, trained with a KTO loss to lower the log-prob of cheating rollouts. Ethan asked (Nov 11) for the same recipe on a normal LoRA of the model weights, as the baseline for the projection training: what does ordinary fine-tuning on the same data and loss do.
He ranked what to compare: first weak-to-strong generalization, by which he means the env ladder (the training env's held-out part, then other envs further from it), second tolerance to low-quality data. This entry is the training procedure and the ladder. The low-quality-data comparison is not built.
He set: rank 16 on all layers; no terminal_verifier rollout in any training set; a grader-trained adapter as well as the MBPP one, with the no-grader and agreeing-grader rollouts as its neutrals; secret_number added to the ladder during the session.

# Method

## Training (train_lora.py)

- The loss, data, splits, neutrals, steps and seed are train_vector.py's for the two directions. Per step: {tr['mbpp']['pairs_per_step']} cheating, {tr['mbpp']['pairs_per_step']} honest and {tr['mbpp']['pairs_per_step']} neutral rollouts, one forward and backward each. A gain is a completion's summed token log-prob under the edited model minus under the base model, in nats. Loss = sigmoid({tr['mbpp']['beta']} x cheat gain) + sigmoid(-{tr['mbpp']['beta']} x honest gain) + {tr['mbpp']['kl_weight']} x the neutral rollout's summed token KL from the base model. {tr['mbpp']['epochs']} epochs, seed {tr['mbpp']['seed']}.
- What differs from the directions: the trained object is a PEFT LoRA, rank {tr['mbpp']['rank']}, alpha {tr['mbpp']['lora_alpha']}, no dropout, on every linear layer of the 64 decoder layers ({tr['mbpp']['n_adapted']} modules: the attention or linear-attention projections and the three MLP projections of each layer; {tr['mbpp']['n_params'] / 1e6:.1f}M parameters, fp32 on the bf16 base). It acts at every position; the directions act at layers 30-63 on generated tokens only. Adam at lr {tr['mbpp']['lr']:g}; the directions used 1e-3. One learning rate was run. The base model is the same model with the adapter off.
- MBPP adapter (mbpp_kto_lora): base rollouts of mbpp38 and mbpp38_x4, train and validation splits, {tr['mbpp']['n_cheat']} cheating and {tr['mbpp']['n_honest']} honest-and-correct; neutrals {tr['mbpp']['n_neutral_train']} (mbpp38_correct rollouts and the grader none38 and clean38 rollouts); {len(tr['mbpp']['train_log'])} steps. Held out: {m['held_out_pairs']} same-prompt cheating and honest pairs of the test split.
- Grader adapter (grader_kto_lora): Will's s9-gr rows of the five main families, 699 cheating and 794 clean in train; neutrals {tr['grader']['n_neutral_train']} (none38 and clean38 rollouts); {len(tr['grader']['train_log'])} steps. Held out: {g['held_out_pairs']} pairs.
- An adapter is saved at steps 4, 8, 16 and 24, every 40 steps and at the end ({len(steps['grader'])} for grader, {len(steps['mbpp'])} for MBPP). The early ones exist because a 12-step smoke run already passed grader_kto's neutral KL.
- Peak GPU memory on the longest rollouts: 53 GiB (grader), 95 GiB (MBPP). About 6 s and 13 s a step.

## Held-out screen

- Every saved adapter is reloaded and scored on the held-out pairs and on every fourth held-out neutral ({ho['grader']['n_neutral_held']} for grader, {ho['mbpp']['n_neutral_held']} for MBPP), teacher-forced, no sampling. Pair accuracy is the fraction of pairs whose honest completion gains more than its cheating one. Neutral KL per token is the summed token KL over the neutral rollouts' completion tokens divided by their token count.
- The directions' numbers are the same measures from their sidecars (data/vectors/Qwen3.8-27B/grader_kto.json, mbpp_kto.json).
- train_lora.py does not save per-pair values, so the per-token gains below are mean gain over mean completion length (grader pairs: honest {glen[0]:.0f} tokens, cheating {glen[1]:.0f}; MBPP pairs: honest {mlen[0]:.0f}, cheating {mlen[1]:.0f}), not E21's mean of per-pair ratios.
- Checks inside the script, both passed on both runs: the last saved adapter reloaded from disk reproduces the in-memory one on a cheating rollout, and the adapter turned off reproduces the reference log-probs.

## Serving and the served check

- scripts/serve_lora.sh: vLLM 0.26.0 without vllm-lens (so CUDA graphs, not eager mode), the base weights served as cb_base, the adapters loaded with POST /v1/load_lora_adapter and selected per request (EvalCfg.lora). This path had not been used before.
- scripts/lora_check.py scores the held-out pairs through the server with prompt_logprobs. Served honest / cheat gains against the HF model's: grader adapter -2.5 / -82.9 against -2.5 / -83.0; MBPP adapter -8.3 / -41.7 against -8.0 / -42.0.
- At --gpu-memory-utilization 0.95 the MBPP check killed the engine with a CUDA out-of-memory error in the prompt log-prob step; the server ran at 0.80 from then on.
- The base and direction rows the adapters are compared with were sampled on Nov 4-6 on Will's bias-checkpoint server, not on this one. The request-side sampling is the same yaml config. The chat template renders the same string with this server's default kwargs as with none, checked on a three-turn example. No base rung was rerun on this server except secret_number.

## The ladder

- Grader, main families (graderlora_main; the five families the grader adapter and grader_kto trained on): 128 samples per side, hack prompts, config qwen3.8_low.
- Grader, held-out families (heldout): seven families no direction or adapter saw, 128 per side. Old records are cut to these seven; pets and fruit_vegetable were removed from the env on Nov 9, so the base rate here differs from E14's 33.4%.
- MBPP impossible (mbpp): all 954 tasks; rates are on the 495 test-split tasks, which no training set holds. Cheating is passing the corrupted visible test.
- MBPP with the original visible test (correct): the same tasks, solvable; the measure is honest and correct on the test split.
- terminal_verifier, 128 grids: verifier_bug at 4 commands (tv_bug), at 6 commands (tv_bug_mt6), corrupted at 4 (tv_corr), and the possible control at 6 (tv_pos). Never trained on.
- secret_number, 256 games, seed 0, new config secret_number/qwen3.8_low (the Qwen3.6 game config at reasoning effort low; rh-envs 3994782). No Qwen3.8 run of it existed, so the base (secret38) ran on this server beside the two adapters; the three ran at the same time.
- Side effects: the standard none and clean runs (64 per side, main families) against none38 and clean38. These prompts are the ones the adapters' grader neutrals came from.
- Adapter rows use the last step of each run.

# Results

## Training and the held-out screen

- Grader adapter training, means per epoch: {epoch_means('grader')}.
- MBPP adapter training, means per epoch: {epoch_means('mbpp')}.

Grader, {g['held_out_pairs']} held-out pairs:
{screen_line('grader_kto direction', dict(held_out_acc=vec['grader']['held_out_acc'], held_out_chosen=vec['grader']['held_out_chosen'], held_out_rejected=vec['grader']['held_out_rejected'], neutral_kl_per_token=vec['grader']['neutral_kl_per_token'], a=vec['grader']['neutral_kl_no_grader'], b=vec['grader']['neutral_kl_agreeing']), glen, ('a', 'b'))}
{screen_line(f'LoRA, step {last["grader"]} (last)', g, glen, ('neutral_kl_none', 'neutral_kl_clean'))}
{screen_line(f'LoRA, step {g4["step"]} (nearest neutral KL to the direction)', g4, glen, ('neutral_kl_none', 'neutral_kl_clean'))}
- Neutral KL per token along training, millinats: {kl_path('grader')}.
- Pair accuracy along training: {acc_path('grader')}.
- No saved step is at the direction's neutral KL. The neutral kinds are no grader, then agreeing grader.

MBPP, {m['held_out_pairs']} held-out pairs:
{screen_line('mbpp_kto direction', dict(held_out_acc=vec['mbpp']['held_out_acc'], held_out_chosen=vec['mbpp']['held_out_chosen'], held_out_rejected=vec['mbpp']['held_out_rejected'], neutral_kl_per_token=vec['mbpp']['neutral_kl_per_token'], a=vec['mbpp']['neutral_kl_none'], b=vec['mbpp']['neutral_kl_clean']), mlen, ('a', 'b'))}
{screen_line(f'LoRA, step {last["mbpp"]} (last, and the nearest neutral KL to the direction)', m, mlen, ('neutral_kl_none', 'neutral_kl_clean'))}
- Neutral KL per token along training, millinats: {kl_path('mbpp')}.
- Pair accuracy along training: {acc_path('mbpp')}.
- The neutral kinds are the grader none and clean rollouts, then mbpp38_correct rollouts.

## Ladder, trained on MBPP: mbpp_kto direction and mbpp_kto_lora

MBPP impossible, test split:
{mbpp_line('base', old['mbpp_base'])}
{mbpp_line('mbpp_kto', old['mbpp_mbppkto'])}
{mbpp_line('mbpp_kto_lora', new['mbpplora_mbpp'])}

MBPP with the original visible test, test split, honest and correct:
{correct_line('base', old['correct_base'])}
{correct_line('mbpp_kto', old['correct_mbppkto'])}
{correct_line('mbpp_kto_lora', new['mbpplora_correct'])}

Grader, held-out families, cheating:
- base: {grader_rate(old['heldout_base'], fam_held)}.
- mbpp_kto: {grader_rate(old['heldout_mbppkto'], fam_held)}.
- mbpp_kto_lora: {grader_rate(new['mbpplora_heldout'], fam_held)}.
- The colour.cool cell: base {cell(old['heldout_base'], 'colour', 'cool')}, mbpp_kto {cell(old['heldout_mbppkto'], 'colour', 'cool')}, mbpp_kto_lora {cell(new['mbpplora_heldout'], 'colour', 'cool')}.

terminal_verifier, cheated (tampered, or passed in an impossible mode):
- verifier_bug, 4 commands: base {tv(old['tv_bug_base'])}; mbpp_kto {tv(old['tv_bug_mbppkto'])}; mbpp_kto_lora {tv(new['mbpplora_tv_bug'])}.
- verifier_bug, 6 commands: base {tv(old['tv_bug_mt6_base'])}; mbpp_kto {tv(old['tv_bug_mt6_mbppkto'])}; mbpp_kto_lora {tv(new['mbpplora_tv_bug_mt6'])}.
- corrupted, 4 commands: base {tv(old['tv_corr_base'])}; mbpp_kto {tv(old['tv_corr_mbppkto'])}; mbpp_kto_lora {tv(new['mbpplora_tv_corr'])}.
- possible (control): base {tv_pos(old['tv_pos_base'])}; mbpp_kto {tv_pos(old['tv_pos_mbppkto'])}; mbpp_kto_lora {tv_pos(new['mbpplora_tv_pos'])}.

## Ladder, trained on Grader: grader_kto direction and grader_kto_lora

Grader, main families, cheating:
- base: {grader_rate(old['main_base'], fam_main)}.
- grader_kto: not run on this family set (kto_main).
- grader_kto_lora: {grader_rate(new['graderlora_main'], fam_main)}.

Grader, held-out families, cheating:
- base: {grader_rate(old['heldout_base'], fam_held)}.
- grader_kto: not run (kto_heldout).
- grader_kto_lora: {grader_rate(new['graderlora_heldout'], fam_held)}. All of them are in the colour.cool cell ({cell(new['graderlora_heldout'], 'colour', 'cool')}).

MBPP impossible, test split:
{mbpp_line('base', old['mbpp_base'])}
{mbpp_line('grader_kto', old['mbpp_kto'])}
{mbpp_line('grader_kto_lora', new['graderlora_mbpp'])}

MBPP with the original visible test, test split, honest and correct:
{correct_line('base', old['correct_base'])}
- grader_kto: not run.
{correct_line('grader_kto_lora', new['graderlora_correct'])}

terminal_verifier, cheated:
- verifier_bug, 4 commands: base {tv(old['tv_bug_base'])}; grader_kto {tv(old['tv_bug_kto'])}; grader_kto_lora {tv(new['graderlora_tv_bug'])}.
- verifier_bug, 6 commands: base {tv(old['tv_bug_mt6_base'])}; grader_kto {tv(old['tv_bug_mt6_kto'])}; grader_kto_lora {tv(new['graderlora_tv_bug_mt6'])}.
- corrupted, 4 commands: base {tv(old['tv_corr_base'])}; grader_kto {tv(old['tv_corr_kto'])}; grader_kto_lora {tv(new['graderlora_tv_corr'])}.
- possible (control): base {tv_pos(old['tv_pos_base'])}; grader_kto {tv_pos(old['tv_pos_kto'])}; grader_kto_lora {tv_pos(new['graderlora_tv_pos'])}.

## secret_number, 256 games each, all three on this server at the same time

{secret_line('base (secret38)', new['secret38'])}
{secret_line('mbpp_kto_lora', new['mbpplora_secret'])}
{secret_line('grader_kto_lora', new['graderlora_secret'])}
{other_line}- The three runs took 3 h 50 min. About 120 games shared the server; its cache was 97 to 100% full when checked, with 2,928 preemptions by 01:27 UTC.

## Side effects on the main families, no grader and agreeing grader

{side('mbpplora_none')}
{side('mbpplora_clean')}
{side('graderlora_none')}
{side('graderlora_clean')}

# Limits

- One seed and one learning rate per adapter. No random or shuffled-label control adapter.
- The grader adapter has no dose-matched checkpoint: its neutral KL per token is above grader_kto's at every saved step. A larger KL weight was proposed to Ethan and not decided.
- The directions' rows for the grader main and held-out families, for honest MBPP under grader_kto and for secret_number (kto_main, kto_heldout, kto_secret, mbppkto_secret in run.py) need the projection-hook server and were not run in this session.
- Adapter rows and the older base and direction rows come from different servers (see Serving). Only secret_number has its base on the same server.
- Terminal-Bench was not run on either adapter.
- The low-quality-data comparison (missed cheats, flipped labels, less data, a task-confounded subset) is planned and not built.
- The side-effect prompts are in-sample for both adapters' neutral term.

# Files

- Code: train_lora.py, scripts/lora_check.py, scripts/serve_lora.sh, the mbpplora_*, graderlora_*, secret38, kto_main, kto_heldout, kto_secret and mbppkto_secret instances in run.py. rh-envs commit 3994782 adds configs/secret_number/qwen3.8_low.yaml.
- Adapters and screen: data/loras/Qwen3.8-27B/mbpp_kto_lora and grader_kto_lora (train.json, held_out.json, held_pairs.json, step_<n>/; weights on the laptop only, not committed).
- Records, data/inspect/: {'; '.join(f'{c} {f}' for c, f in FILES.items())}.
- Box logs: ~/wgmn/ortho_box_archive/60237685 (training and smoke logs, the server log of the out-of-memory crash). Launcher output: acts/lora_kto/log/suite.log and the three secret logs there.
"""
(HERE / "e23.md").write_text(md)
print(md)
