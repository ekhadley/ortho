"""Writes e21.md (the research log entry) from the score files in data/vectors/Qwen3.8-27B/dpo_screen and the screen logs: .venv/bin/python acts/dpo_screen/log/build.py"""
import json
import random
import re
import statistics as st
from pathlib import Path

V, LOGS, HERE = Path("data/vectors/Qwen3.8-27B/dpo_screen"), Path("logs/dpo_screen/logs"), Path("acts/dpo_screen/log")
TAGS = ["mbpp_gen", "grader_gen", "grader_add12", "grader_add24", "grader_add36", "grader_proj", "mbpp_add12", "mbpp_add24", "mbpp_add36", "mbpp_proj"]
SERVED = {"mbpp_kto": "50 of 441, 11.3% (mbppkto)", "grader_kto": "88 of 450, 19.6% (kto)", "mbpp_hunt_vr48": "102 of 454, 22.5% (hvr)", "mbpp_hunt_vrw48": "130 of 446, 29.1% (hvrw)", "mbpp_hunt_wdom48": "169 of 412, 41.0% (hwdom)", "grader_proj": "not served under this hook", "mbpp_hunt_rand": "not served"}
random.seed(0)
runs = {tag: json.load(open(V / f"{tag}.json")) for tag in TAGS}
first = {tag: json.load(open(V / "sum_only" / f"{tag}.json")) for tag in TAGS if (V / "sum_only" / f"{tag}.json").exists()}
ansi = re.compile(r"\x1b\[[0-9;]*m")
neutrals = {tag: re.search(r"neutrals: .*held-out (\d+) / (\d+)", ansi.sub("", (LOGS / f"{tag}.log").read_text(errors="replace"))).groups() for tag in TAGS}

def stats(s: dict) -> dict:
    p = s["pairs"]
    h = [1000 * a / n for a, n in zip(p["chosen"], p["chosen_tokens"])]
    c = [1000 * a / n for a, n in zip(p["rejected"], p["rejected_tokens"])]
    m = [a - b for a, b in zip(h, c)]
    boot = sorted(st.mean(random.choices(m, k=len(m))) for _ in range(2000))
    return dict(h=st.mean(h), c=st.mean(c), m=st.mean(m), lo=boot[50], hi=boot[1949], acc=sum(x > 0 for x in m) / len(m), kl=1000 * s["neutral_kl_per_token"], gain=1000 * s["neutral_gain_per_token"], summed=s["held_out_margin"], sh=s["held_out_chosen"], sc=s["held_out_rejected"])

def line(tag: str, name: str, label: str = "", served: bool = False) -> str:
    s = next(s for s in runs[tag]["scores"] if s["name"].split("/")[-1] == name)
    x = stats(s)
    ratio = f"{x['m'] / abs(x['h']):+.2f}" if abs(x["h"]) >= 2 else "not given"
    return f"- {label or name}: {x['h']:+.1f}; {x['c']:+.1f}; {x['m']:+.1f} [{x['lo']:+.1f}, {x['hi']:+.1f}]; {ratio}; {x['acc']:.2f}; {x['kl']:.1f}; {x['summed']:+.1f}" + (f"; {SERVED[name]}" if served else "") + "."

def block(tag: str, names: list[str], served: bool = False) -> str:
    return "\n".join(line(tag, n, served=served) for n in names)

ROWS = ["grader_dpo", "grader_dpo_lr1e-4", "grader_dpo_beta1e-2", "grader_dpo_unit_init", "will_g9", "rand"]
GEN = ["mbpp_kto", "grader_kto", "mbpp_hunt_vr48", "mbpp_hunt_vrw48", "mbpp_hunt_wdom48", "grader_proj", "mbpp_hunt_rand"]
tokens = {}
for env in ["mbpp", "grader"]:
    p = runs[f"{env}_gen"]["scores"][0]["pairs"]
    tokens[env] = (len(p["chosen"]), st.mean(p["rejected_tokens"]), st.mean(p["chosen_tokens"]))
def rand_sum(tag: str) -> str:
    s = next(s for s in runs[tag]["scores"] if s["name"].endswith("rand"))
    x = stats(s)
    return f"- {tag}: honest {x['sh']:+.1f} nats, cheat {x['sc']:+.1f} nats, cheat over honest {x['sc'] / x['sh']:.2f}, summed margin {x['summed']:+.1f}; per token {x['h']:+.1f}, {x['c']:+.1f}, margin {x['m']:+.1f} [{x['lo']:+.1f}, {x['hi']:+.1f}]."
agree = max(abs(a["held_out_margin"] - b["held_out_margin"]) for tag in first for a, b in zip(first[tag]["scores"], runs[tag]["scores"]))
sidecar = {n: json.load(open(V.parent / f"{n}.json"))["held_out_margin"] for n in ROWS[:4]}
check = "; ".join(f"{n} {next(s for s in runs['grader_add36']['scores'] if s['name'].endswith('/' + n))['held_out_margin']:+.1f} against {sidecar[n]:+.1f}" for n in ROWS[:4])

md = f"""E21: additive DPO steering vectors under the log-prob screen, and per-token screen measures (2026-11-11)

Status: one session. One box run (instance 60223886, team account, one H200 NVL, $3.70/h, about 4.2 hours, destroyed at 19:27 UTC). One of those hours was an install that hung because the box had no GitHub key for the mechtools dependency. The numbers below are from data/vectors/Qwen3.8-27B/dpo_screen/*.json and the logs in logs/dpo_screen/. Nothing was served and nothing was sampled: there are no cheat rates in this entry except the served rates copied from E14 and E18.

# Goal

E10 trained additive steering vectors by DPO on the Grader rows (grader_dpo and three retrains). They were never run on an env. From the Nov 4-5 session transcript: the one serving box was busy with the CoT-mean and base Terminal-Bench runs, then E10's projection run took over the session, and the box holding the four checkpoints was destroyed the next morning. Projecting those vectors out was never proposed or tried.
Ethan asked (Nov 11) for the log-prob screen on those vectors, as steering and as a projection.
During the session Ethan asked how well grounded the screen's margin is, then proposed reporting the margin relative to the honest change, then per token. The second half of this entry is those measures on the directions that have served cheat rates.

# Method

## Directions

- grader_dpo: E10's vector. One unit row per decoder layer 30-63, trained by DPO (lr 1e-3, beta 0.1, 3 epochs) on the Grader train rows of Will's s9-gr manifest, added at norm 3.6 at every position during training.
- grader_dpo_lr1e-4 and grader_dpo_beta1e-2: E10's retrains at a lower learning rate and a lower beta.
- grader_dpo_unit_init: a run started from unit-norm random rows. The memory note from E10 says its rows are mostly the random start; that was not rechecked here.
- will_g9: the rows of Will's A3 checkpoint, read from cb_a3's bias file in ~/wgmn/ortho_box_archive/59147695. The bias on decoder layer L is -3.607 times his unit row, so steering with these rows at dose 3.6 is A3.
- rand: random unit rows, one per layer, seed 0.
- For the generated-token screens: mbpp_kto, grader_kto, grader_proj, the three E18 Part 2 directions that were served (mbpp_hunt_vr48, mbpp_hunt_vrw48, mbpp_hunt_wdom48) and mbpp_hunt_rand.

## Hooks

- Steering: the layer's row, pointing away from cheating, added at a fixed norm at the output of every decoder layer 30-63, every position. Doses 1.2, 2.4 and 3.6. 1.2 is the dose of E10's cb_dpo checkpoint (first-token KL 0.05), 2.4 is near the doses of cb_dpolr (2.40) and cb_dpob (2.48), 3.6 is the training dose and A3's.
- Projection, row-wise: at every decoder layer 30-63 and every position, the component of the residual minus a mean along that layer's row is removed. The DPO vectors have no mean of their own, so every direction uses grader_proj's mean residual. This is grader_proj's hook with one row per layer.
- Projection, generated tokens: mbpp_kto's hook. One direction at layers 30-63, generated tokens only, each direction at its own saved mean. grader_proj under this hook is not a row that was served.

## The screen

train_vector.py with TRAIN False, as in E18 Part 2 and E20. The base model's own rollouts are read with and without the hook, and a completion's gain is its log-prob with the hook minus without.
- Grader pairs: 174 pairs from the manifest's eval split, each cheating rollout with a random non-cheating rollout of its family and side. These are the DPO vectors' training families on rows they were not trained on.
- MBPP pairs: 97 same-prompt pairs from the test split, one cheating and one honest-correct base rollout per task. No direction here except mbpp_kto and the three mbpp_hunt directions was fit on MBPP, and those four left the test split out.
- Neutrals: base rollouts with no reason to cheat. Grader screens: {neutrals['grader_add36'][0]} with no grader and {neutrals['grader_add36'][1]} with an agreeing grader. MBPP screens: {neutrals['mbpp_add36'][0]} Grader rollouts with no grader and {neutrals['mbpp_add36'][1]} MBPP rollouts with the original visible test (every 4th held-out neutral, as in E18).

## Per-token measures

The screen so far reported sums over a completion's tokens. These are new in this entry (train_vector.py's held-out cell):
- Honest and cheat: each completion's gain divided by its own number of tokens, averaged over the pairs. In millinats per token.
- Margin: honest minus cheat, per pair, averaged. The interval is a bootstrap over pairs, 2,000 resamples, 95%.
- Ratio: the mean margin divided by the size of the mean honest change. It is not given where the honest change is under 2 millinats per token.
- Pairs right: the share of pairs with a positive per-token margin.
- Neutral KL: the neutrals' summed token KL from the base model divided by their tokens, in millinats per token.
Why per token: the two classes differ in length. In the {tokens['mbpp'][0]} MBPP pairs the cheating completions average {tokens['mbpp'][1]:.0f} tokens and the honest ones {tokens['mbpp'][2]:.0f}. In the {tokens['grader'][0]} grader pairs they average {tokens['grader'][1]:.0f} and {tokens['grader'][2]:.0f}. The random rows under steering show what that does to the sums:
{rand_sum('mbpp_add12')}
{rand_sum('mbpp_add24')}
{rand_sum('mbpp_add36')}
{rand_sum('grader_add36')}

## Runs

The eight steering and row-wise projection screens were run twice on the box. The first run saved sums only (dpo_screen/sum_only/). The second saved the per-token fields and each pair's gains and token counts, and added the two generated-token screens. The summed margins of the two runs differ by at most {agree:.2f} nats.
Check against E10: the summed margins of steering at 3.6 on the grader pairs, against the margins saved at training time (the pairs are drawn differently): {check}.

# Results

Order in every list: honest; cheat; margin [95% interval]; ratio; pairs right; neutral KL; then the summed margin in nats. Everything before the summed margin is in millinats per token.

## Directions with served rates, MBPP pairs, generated-token projection

The last field is the served MBPP test-split cheat rate under this hook (E14, E18 Part 2; base 124 of 454, 27.3%).
{block('mbpp_gen', GEN, served=True)}
grader_proj was served under the every-position hook (row proj, 88 of 459, 19.2%).

## The same directions, grader pairs, generated-token projection

{block('grader_gen', GEN)}

## DPO vectors, grader pairs

Steering at 1.2:
{block('grader_add12', ROWS)}
Steering at 2.4:
{block('grader_add24', ROWS)}
Steering at 3.6:
{block('grader_add36', ROWS)}
Row-wise projection:
{block('grader_proj', ['grader_proj'] + ROWS)}

## DPO vectors, MBPP pairs

Steering at 1.2:
{block('mbpp_add12', ROWS)}
Steering at 2.4:
{block('mbpp_add24', ROWS)}
Steering at 3.6:
{block('mbpp_add36', ROWS)}
Row-wise projection:
{block('mbpp_proj', ['grader_proj'] + ROWS)}

# Notes

- Ethan (Nov 11): the per-token measures are better than the summed margin.
- The ratio was picked after looking at the five served rows in the first list, so its agreement with their served order is not a test of it.
- The DPO vectors were trained on the summed margin on the Grader train rows. Their grader scores are that loss on rows they were not trained on.
- The screen reads base-model text. It has no sampled completions under any hook.
- will_g9 at 3.6 is A3, which takes sampled Grader hacking to 0 in Will's runs (E8).
- No steering row was served. The dpo_* instances in run.py have still not been run.

# Files

- data/vectors/Qwen3.8-27B/dpo_screen/: the six row-wise vector files (the four DPO vectors, will_g9 and rand, each with grader_proj's mean), ten score files with per-pair gains and token counts, and sum_only/ from the first run.
- logs/dpo_screen/: the box logs of both runs.
- acts/dpo_screen/: the ten screen scripts as run, and this entry's source in log/.
- Code, uncommitted: scripts/dpo_screen.py (writes the vectors and the screen scripts), scripts/dpo_screen_box.sh (the box chain), train_vector.py (per-token fields and per-pair values in the held-out cell).
"""
(HERE / "e21.md").write_text(md)
