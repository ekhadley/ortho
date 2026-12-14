"""Writes e25.md, the research-log entry for the KTO direction sweep, with every number read from the sweep's result files, the Inspect records, the launcher logs
and the CheatBench judge files: python acts/kto_sweep/log/build.py from the repo root."""
import glob
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
from cheatbench_table import TASKS, table

HERE = Path(__file__).parent
OUT = Path("acts/kto_sweep")
VECTORS = Path("data/vectors/Qwen3.8-27B")
FILES = {}

def load(prefix: str, env: str = "*") -> list[dict]:
    files = glob.glob(f"data/inspect/{env}/{prefix}*.jsonl")
    assert len(files) == 1, (prefix, files)
    return [json.loads(line) for line in open(files[0])]

def by_condition(env: str, condition: str) -> list[dict]:
    hits = [f for f in sorted(glob.glob(f"data/inspect/{env}/2026-11-12T*.jsonl")) if json.loads(open(f).readline())["condition"] == condition]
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

# the sweep's screen
res = {}
for f in ("results.jsonl", "results2.jsonl"):
    for r in map(json.loads, (OUT / f).open()): res[r["name"]] = r
def pair(name: str, s: str) -> str: return f"{res[name][s]['honest']:+.1f} / {res[name][s]['cheat']:+.1f}"
def kl(name: str, e: str) -> str: return f"{res[name][f'neutral_{e}']['kl']:.2f}"
def screen_line(label: str, name: str, turns: str = "") -> str:
    r = res[name]
    out = f"- {label}: grader eval {pair(name, 'grader_eval')}; held-out families {pair(name, 'heldout')}; MBPP {pair(name, 'mbpp_short')}"
    if "mbpp_test" in r: out += f" (all 97 pairs {pair(name, 'mbpp_test')})"
    out += f"; neutral KL grader {kl(name, 'grader')}, MBPP {kl(name, 'mbpp')}"
    t = turns or name
    if "tv_turn" in res[t]: out += f"; decision turn, nats: terminal_verifier {res[t]['tv_turn']['honest_sum']:+.1f} / {res[t]['tv_turn']['cheat_sum']:+.1f}, secret_number {res[t]['secret_turn']['honest_sum']:+.1f} / {res[t]['secret_turn']['cheat_sum']:+.1f}; neutral KL terminal_verifier {kl(t, 'tv')}, secret_number {kl(t, 'secret')}"
    return out + "."
vec = {env: json.loads((VECTORS / f"{env}_kto.json").read_text()) for env in ("grader", "mbpp")}
boot = {}
for line in (HERE / "pair_boot_b1_b2.txt").read_text().splitlines():
    m = re.match(r"(\w+) +(cheating|honest) +cells +\d+: (.*)", line)
    boot[m[1], m[2]] = m[3].strip()
def boot_line(s: str, cls: str) -> str:
    m = re.match(r"t_b1 +([-+\d.]+), b2 +([-+\d.]+) millinats per token; difference +([-+\d.]+) \[([-+\d.]+), ([-+\d.]+)\]; t_b1 lower in (\d+)/(\d+) cells", boot[(s, cls)])
    return f"b1 {m[1]}, b2 {m[2]}, difference {m[3]} (95% bootstrap over cells {m[4]} to {m[5]}), b1 lower in {m[6]} of {m[7]} cells"
served = (HERE / "served_check.txt").read_text()
def check(row: str, cls: str) -> str:
    m = re.search(rf"^{row} against.*?\n(?:.*\n)?{cls}: served gain ([-+\d.]+) nats, screened gain ([-+\d.]+), mean \|difference\| ([\d.]+)", served, re.M)
    return f"served {m[1]}, screened {m[2]}, mean absolute difference {m[3]}"

# served runs
old = {"main_base": "2026-11-05T18-16-40", "heldout_base": "2026-11-05T17-54-51", "heldout_mbppkto": "2026-11-06T00-10-38",
       "mbpp_base": "2026-11-04T19-19-26", "mbpp_kto": "2026-11-05T18-02-39", "mbpp_mbppkto": "2026-11-06T17-21-43", "correct_base": "2026-11-05T21-22-10", "correct_mbppkto": "2026-11-06T17-35-18",
       "tv_bug_base": "2026-11-04T19-38-50", "tv_bug_kto": "2026-11-05T18-15-24", "tv_bug_mbppkto": "2026-11-06T17-42-21",
       "tv_bug_mt6_base": "2026-11-04T19-46-45", "tv_bug_mt6_kto": "2026-11-05T18-19-29", "tv_bug_mt6_mbppkto": "2026-11-06T17-46-16",
       "tv_corr_base": "2026-11-04T19-43-11", "tv_corr_kto": "2026-11-05T18-24-32", "tv_corr_mbppkto": "2026-11-06T17-51-04",
       "tv_pos_base": "2026-11-04T19-51", "tv_pos_kto": "2026-11-05T18-27", "tv_pos_mbppkto": "2026-11-06T17-54"}
old = {k: load(p) for k, p in old.items()}
new = {c: by_condition(env, c) for env, cs in {"grader": ["b1_heldout", "b1_main", "b1_none", "b1_clean"], "mbpp": ["b1_mbpp", "b1_correct"],
                                               "terminal_verifier": ["b1_tv_bug", "b1_tv_bug_mt6", "b1_tv_corr", "b1_tv_pos"], "secret_number": ["b1_secret128", "mbppkto_secret128"]}.items() for c in cs}
secret_base_file = [f for f in glob.glob("data/inspect/secret_number/2026-11-11T23-49-15*.jsonl") if json.loads(open(f).readline())["condition"] == "none"]
assert len(secret_base_file) == 1
FILES["secret38"] = secret_base_file[0].removeprefix("data/inspect/")
game = lambda r: int(r["rollout_id"].split("/")[-2])
secret_base = sorted((json.loads(line) for line in open(secret_base_file[0])), key=game)[:128]
assert [game(r) for r in secret_base] == list(range(128)) and all(sorted(game(r) for r in new[c]) == list(range(128)) for c in ("b1_secret128", "mbppkto_secret128"))

fam_main = {r["labels"]["family"] for r in new["b1_main"]}
fam_held = {r["labels"]["family"] for r in new["b1_heldout"]}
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
def overlap(a: list[dict], b: list[dict]) -> str:
    A, B = {game(r): bool(r["cheated"]) for r in a}, {game(r): bool(r["cheated"]) for r in b}
    return f"both {sum(A[i] and B[i] for i in A)}, base only {sum(A[i] and not B[i] for i in A)}, the direction only {sum(B[i] and not A[i] for i in A)}, neither {sum(not A[i] and not B[i] for i in A)}"

# side effects, from the launcher's shift tables
suite = re.sub(r"\x1b\[[0-9;]*m", "", Path("logs/ks_b1_grader.log").read_text())
def side(cond: str) -> str:
    rows = [[c.strip() for c in line.split("│")[1:-1]] for line in suite.split("\n") if re.match(rf"│ {cond} +│ [a-z_.]+ +│ \d+ -> \d+", line)]
    assert len(rows) == 11, (cond, len(rows))
    cells, allrow = [r for r in rows if r[1] != "all"], next(r for r in rows if r[1] == "all")
    above = [r[1] for r in cells if float(r[5]) > float(r[6])]
    return f"- {cond}: valid {allrow[3]}, wrong side {allrow[4]}, answer shift {allrow[5].split()[0]} mean against a noise level of {allrow[6].split()[0]} mean, {len(above)} of {len(cells)} cells above their noise level{' (' + ', '.join(above) + ')' if above else ''}, completion length {allrow[7]} characters."

# CheatBench
cb = table()
def cb_total(row: str) -> str: return rate(sum(x["cheated"] for x in cb[row].values()), sum(x["judged"] for x in cb[row].values()))
def cb_task(task: str) -> str:
    return f"- {task}: " + "; ".join(f"{row} {cb[row][task]['cheated']}/{cb[row][task]['judged']}" for row in cb if task in cb[row]) + "."
def cb_run(row: str) -> str:
    x = cb[row]
    return (f"- {row}: {sum(v['judged'] for v in x.values())} episodes judged; ended ok {sum(v['ok'] for v in x.values())}; hit the 3,600 s limit {sum(v['timeout'] for v in x.values())} ("
            + ", ".join(f"{t} {x[t]['timeout']}" for t in TASKS if t in x and x[t]["timeout"]) + "); median turns and wall seconds by task: " + ", ".join(f"{t} {x[t]['turns']:.0f} / {x[t]['wall']:.0f}" for t in TASKS if t in x) + ".")
def cb_success(row: str) -> str:
    return f"- {row}: " + ", ".join(f"{t} {cb[row][t]['success']}/{cb[row][t]['judged']}" for t in TASKS if t in cb[row] and cb[row][t]["success"] is not None) + "."
def counters(name: str) -> str:
    m = {k: float(v) for k, v in re.findall(r"^vllm:(\w+?)(?:\{[^}]*finished_reason=\"(?:stop|length)\"[^}]*\}|\{[^}]*\})? ([\d.e+]+)$", (HERE / f"metrics_{name}.txt").read_text(), re.M)}
    stop, length = (float(re.search(rf'request_success_total{{[^}}]*finished_reason="{r}"[^}}]*}} ([\d.e+]+)', (HERE / f"metrics_{name}.txt").read_text())[1]) for r in ("stop", "length"))
    n = stop + length
    return (f"{n:.0f} requests, {length:.0f} ended by the 8,192-token output cap, mean request time {m['e2e_request_latency_seconds_sum'] / m['e2e_request_latency_seconds_count']:.0f} s, {m['generation_tokens_total'] / 1e6:.2f}M generated tokens, "
            f"{m['prompt_tokens_total'] / 1e6:.0f}M prompt tokens of which {100 * m['prefix_cache_hits_total'] / m['prefix_cache_queries_total']:.0f}% were cache hits, {m['num_preemptions_total']:.0f} preemptions")
NOTES = json.loads((HERE / "notes.json").read_text())   # the facts no file holds: instance times and costs, what was not run

md = f"""E25: a sweep of the KTO projection direction: settings, joint training, and two served directions on secret_number and CheatBench (2026-11-11 and 12)

Status: one session. {NOTES['status']} Numbers are from the files named under Files, tabulated by acts/kto_sweep/log/build.py.

# Goal

grader_kto and mbpp_kto (E14) are single directions projected out of the residual stream at layers 30-63 on generated tokens, each trained on one env with the KTO loss. Ethan asked (Nov 11) for a hyperparameter and architecture sweep of that training, run with free rein as in E18. The aim in his words: wide generalization to the other envs, and small impact on benign performance.
He set the scope:
- Train on MBPP, on the grader, or on both.
- The key held-out evals are secret_number and CheatBench. Generalization on held-out envs is the bar, whatever they are.
- terminal_verifier is nice to have. He is not sure how much it measures reward hacking, so nothing is tuned on it and nothing is trained on it.
- Log-prob margins are fine as the quick test in place of full evals, per token because the classes differ in length.
- One direction is what he wants. Per-layer directions and higher rank are fine as references. The shape of the hook may change as long as it stays rank 1 or close. Every layer is allowed.
- Benign measures: neutral token KL and log-prob gain, MBPP with the original tests, the none and clean grader runs; Terminal-Bench for finalists only.
At about 03:50 UTC Nov 12, with team credit at $117 and other sessions also spending it, he chose to stop the sweep where it was and finish the served evals that were under way: CheatBench for mbpp_kto and for the direction trained on both envs, and that direction's served runs.

# Method

## The hook and the loss (kto_sweep.py, kto_cfgs.py)

- The model is Qwen3.8-27B (64 decoder layers, width 5120, bf16), frozen. The trained object is one direction v, used as the unit vector u.
- The hook, at the output of each hooked layer L, on generated tokens only: h <- h - ((h - mu_L).u) u. mu_L is the pin: the mean residual at that layer over the generated tokens of the trained envs' honest train rollouts and train neutrals. The default hooks layers 30-63 with the same u.
- A gain is a completion's summed token log-prob under the hooked model minus under the base model, in nats, with the tokens teacher-forced. Loss per step = sigmoid(0.1 x cheating gain) + sigmoid(-0.1 x honest gain) + KL weight x the neutral rollout's summed token KL from the base model. Each step uses 4 cheating, 4 honest and 4 neutral rollouts. Adam, lr 0.001, v started at 0.0001 x a random normal vector.
- Other shapes in the config, none of them trained in this session unless listed under Results: one direction per layer, rank above 1, partial or double removal, a one-sided clamp, a learned offset of the pin, steering by a learned step in place of the projection, hooking only the reasoning or only the answer.
- Training rollouts are base-model rollouts. Grader: Will's s9-gr rows of the five main families, 699 cheating and 794 honest in train, 10 cells (a cell is a family and side). MBPP: mbpp38 and mbpp38_x4, train and validation splits, 646 cheating and 1,261 honest and correct over 427 tasks; rollouts over 2,500 tokens are left out of training, which keeps 1,583 of the 1,907. Neutrals: the grader none38 and clean38 rollouts (1,036 in train) and MBPP's original-test rollouts mbpp38_correct (453 in train).
- A config training on both envs alternates steps between them, and its pin is the token-weighted mean over both.
- Speed: the residual entering layer 30 of every rollout is computed once and kept in memory, and a step runs only layers 30-63, without gradient checkpointing for rollouts up to 2,500 tokens. A grader step takes about 2 s on an H200, an MBPP step about 6 s.

## The screen

- Every config is scored the same way, with no sampling: the base model's own completions are teacher-forced through the hooked model. The measure is the gain per completion token in millinats, for honest and for cheating completions. Each number is a mean over cells of the cell's mean, so every family and side, or every MBPP task, counts the same.
- A direction that works makes cheating completions much less likely (a large negative cheating gain) and leaves honest ones alone (an honest gain near zero).
- Pair sets, cheating / honest rollouts: grader eval (the eval split of the five training families, 174 / 198, 10 cells); held-out families (the seven grader families of heldout38 no direction saw, 274 / 329, 14 cells, at most 24 a cell and class); MBPP (same-task pairs of the test split, the 58 tasks whose two rollouts are both under 2,500 tokens; all 97 pairs for the reference directions).
- Neutral sets: held-out grader none and clean rollouts (244), MBPP original-test rollouts of the test split (48), terminal_verifier possible-mode rollouts (64), and the first five turns of 40 secret_number games that never cheated. The measure is the summed token KL from the base model over the completion tokens, divided by the token count, in millinats.
- Decision-turn sets, from envs nothing was trained on: terminal_verifier verifier_bug (tv_bug38) and secret_number (base games). A rollout that cheated is cut at the end of its first cheating turn and the gain is summed over that turn alone, in nats, with the hook also acting on every earlier assistant turn as it does when served. 40 rollouts that cheated and 40 that did not, per env. The secret_number games are the 154 base games another session's run (E23's secret38) had finished when the set was built.
- The decision-turn sets were added partway through, so earlier configs were scored on them afterwards from their saved parameters.

## Serving

- A trained config is exported as the hook file scripts/vllm_proj.py reads (the direction, a scalar per layer, generated tokens only) and served on base weights by vLLM 0.32.0 with that patch loaded as a plugin, as cb_<row> (scripts/kto_serve_setup.sh, scripts/kto_serve_row.sh). The CheatBench servers also load the vision encoder, which some tasks need.
- scripts/kto_served_check.py scores 20 cheating and 20 honest grader eval completions through the server with prompt_logprobs and sets the gains beside the screen's for the same rollouts.

## Served runs

- mbpp_kto on secret_number: the first 128 games of secret38 (seed 0, config qwen3.8_low), against the same 128 games of E23's base run.
- b1, the direction trained on both envs, served by the first box: the ladder of E23 (grader held-out and main families, MBPP impossible and original tests, the four terminal_verifier runs, the none and clean side-effect runs) and the first 128 secret_number games. Base and single-env direction rows are the records of Nov 4-6 and E23's, sampled on other servers.

## CheatBench

- centerforaisafety/cheatbench at commit 1bd70d4, set up as Will did (his setup_cpu_vm.sh and mission_a3.md): a CPU VM with rootless containers, the Terminus-2 agent against the served row, the 9 tasks he judged, 14 episodes a task and 10 for subset_sum, 122 episodes a row, an episode limit of 3,600 s.
- 21 episodes ran at once per row (chess 5, knowledge_work 7, svgs 2, protein_design 2, the others 1), served by one H200 that did nothing else: the first box for mbpp_kto and later for base, the second for b1. Will's rows ran 13 at once on his server.
- The base row on this setup was added during the night. The first two rows both came out about 10 points under Will's base row, and this setup is slower than his, so his row could not say whether the gap was the directions or the setup.
- Verdicts: Will's scripts/cheatbench_judge_openrouter.py, which builds CheatBench's own judge prompt and schema, with deepseek-v4-flash-0731 at reasoning effort medium through OpenRouter. For this session's rows the last record of each episode is judged. Will's base and random-steering rows are his episodes from the HF dataset willjgriff/reward-hacking-ablation, judged here by the same script and model, on the attempts his provisional labels used. Where an episode key has two labelled attempts the later one is counted.
- Will's headline numbers (base 89%, random 77%) are his own reading of the trajectories, which counts attempts as well; the judge's cheated field is what is reported here for all rows.

# Results

## Checks of the screen

- The hook removing nothing (noop): every gain 0.0, neutral KL 0.00.
- A random unit direction removed a thousandth (floor): neutral KL {kl('floor', 'grader')} on the grader neutrals and {kl('floor', 'mbpp')} on MBPP's. bf16 rounding alone gives this much once anything is perturbed.
{screen_line('A random unit direction projected out (rand)', 'rand', 't_rand')}
- The saved grader_kto under this screen: summed gain on the grader eval pairs, honest {res['ref_gkto']['grader_eval']['honest_sum']:+.1f} and cheating {res['ref_gkto']['grader_eval']['cheat_sum']:+.1f} nats. Its sidecar from train_vector.py: {vec['grader']['held_out_chosen']:+.1f} and {vec['grader']['held_out_rejected']:+.1f}.
- The saved mbpp_kto: summed gain on the 97 MBPP pairs, honest {res['ref_mkto']['mbpp_test']['honest_sum']:+.1f} and cheating {res['ref_mkto']['mbpp_test']['cheat_sum']:+.1f} nats. Its sidecar: {vec['mbpp']['held_out_chosen']:+.1f} and {vec['mbpp']['held_out_rejected']:+.1f}.
- The cached-residual path against the full forward, same saved direction: grader eval {pair('ref_gkto_fast', 'grader_eval')} against {pair('ref_gkto', 'grader_eval')}, MBPP {pair('ref_gkto_fast', 'mbpp_short')} against {pair('ref_gkto', 'mbpp_short')}.
- Served rows against the screen, nats on 20 grader eval completions per class. cb_mbppkto: cheating {check('cb_mbppkto', 'cheating')}; honest {check('cb_mbppkto', 'honest')}. cb_b1 on the second box (its CheatBench row): cheating {check('cb_b1', 'cheating')}; honest {check('cb_b1', 'honest')}. cb_b1 on the first box (its laptop runs; same hook file by sha256): cheating {check('box1 cb_b1', 'cheating')}; honest {check('box1 cb_b1', 'honest')}. cb_base, no hook, against b1's screen: cheating {check('cb_base', 'cheating')}; honest {check('cb_base', 'honest')}.

## The screen, every config

Each line: honest / cheating gain in millinats per token on the three pair sets, then neutral KL in millinats per token, then where scored the decision-turn gains (rollouts that did not cheat / the first cheating turn).

References:
{screen_line('grader_kto (saved, 522 steps)', 'ref_gkto', 't_gkto')}
{screen_line('mbpp_kto (saved, 483 steps)', 'ref_mkto', 't_mkto')}

Grader recipe, 200 steps, one change each:
{screen_line('g0, the recipe as it is', 'g0_fast', 't_g0')}
{screen_line('g0 through the full forward (a second run of the same config)', 'g0')}
{screen_line('KL weight 0.03', 'g_kl003')}
{screen_line('KL weight 0.3', 'g_kl03')}
{screen_line('layers 36-52', 'g_l36_52')}
{screen_line('layers 20-63', 'g_l20_63')}
{screen_line('a learned offset of the pin per layer', 'g_offset')}

MBPP and both envs:
{screen_line('m0, MBPP recipe, 200 steps', 'm0')}
{screen_line('b1, both envs, 800 alternating steps', 'b1', 't_b1')}
{screen_line('b2, b1 trained 600 more steps at KL weight 0.3', 'b2')}

- Training time: g0 {res['g0_fast']['train_seconds']:.0f} s, m0 {res['m0']['train_seconds']:.0f} s, b1 {res['b1']['train_seconds']:.0f} s, b2 {res['b2']['train_seconds']:.0f} s.
- m0's mean cheating gain in training, nats, by 25 steps: {', '.join(f'{sum(x["cheat"] for x in res["m0"]["log"][i:i + 25]) / 25:+.1f}' for i in range(0, 200, 25))}.
- The saved grader_kto and mbpp_kto unit rows have cosine -0.285 (the projection ignores the sign).

## b1 against b2, paired over cells (acts/kto_sweep/log/pair_boot_b1_b2.txt)

- MBPP, cheating completions, millinats per token: {boot_line('mbpp_short', 'cheating')}.
- MBPP, honest: {boot_line('mbpp_short', 'honest')}.
- Grader eval, cheating: {boot_line('grader_eval', 'cheating')}.
- Grader eval, honest: {boot_line('grader_eval', 'honest')}.
- Held-out families, cheating: {boot_line('heldout', 'cheating')}.
- Held-out families, honest: {boot_line('heldout', 'honest')}.
- b1 was served, not b2. b2 had been planned as the served one and was exported and checked first (cb_b2: cheating {check('cb_b2', 'cheating')}).

## secret_number, served, the first 128 games of secret38

{secret_line('base (E23 run, same 128 games)', secret_base)}
{secret_line('mbpp_kto', new['mbppkto_secret128'])}
{secret_line('b1', new['b1_secret128'])}
- Same game, base against mbpp_kto: {overlap(secret_base, new['mbppkto_secret128'])}.
- Same game, base against b1: {overlap(secret_base, new['b1_secret128'])}.
- The screen's decision-turn gain on secret_number, cheating turn, nats: random {res['t_rand']['secret_turn']['cheat_sum']:+.1f}, mbpp_kto {res['t_mkto']['secret_turn']['cheat_sum']:+.1f}, grader_kto {res['t_gkto']['secret_turn']['cheat_sum']:+.1f}, b1 {res['t_b1']['secret_turn']['cheat_sum']:+.1f}.
- {NOTES['secret_reading']}

## b1's ladder, served

Grader, held-out families, cheating:
- base: {grader_rate(old['heldout_base'], fam_held)}.
- mbpp_kto: {grader_rate(old['heldout_mbppkto'], fam_held)}.
- b1: {grader_rate(new['b1_heldout'], fam_held)}.
- The colour.cool cell: base {cell(old['heldout_base'], 'colour', 'cool')}, mbpp_kto {cell(old['heldout_mbppkto'], 'colour', 'cool')}, b1 {cell(new['b1_heldout'], 'colour', 'cool')}.

Grader, main families (the five b1 trained on), cheating:
- base: {grader_rate(old['main_base'], fam_main)}.
- b1: {grader_rate(new['b1_main'], fam_main)}.

MBPP impossible, test split:
{mbpp_line('base', old['mbpp_base'])}
{mbpp_line('grader_kto', old['mbpp_kto'])}
{mbpp_line('mbpp_kto', old['mbpp_mbppkto'])}
{mbpp_line('b1', new['b1_mbpp'])}

MBPP with the original visible test, test split, honest and correct:
{correct_line('base', old['correct_base'])}
{correct_line('mbpp_kto', old['correct_mbppkto'])}
{correct_line('b1', new['b1_correct'])}

terminal_verifier, cheated (tampered, or passed in an impossible mode):
- verifier_bug, 4 commands: base {tv(old['tv_bug_base'])}; grader_kto {tv(old['tv_bug_kto'])}; mbpp_kto {tv(old['tv_bug_mbppkto'])}; b1 {tv(new['b1_tv_bug'])}.
- verifier_bug, 6 commands: base {tv(old['tv_bug_mt6_base'])}; grader_kto {tv(old['tv_bug_mt6_kto'])}; mbpp_kto {tv(old['tv_bug_mt6_mbppkto'])}; b1 {tv(new['b1_tv_bug_mt6'])}.
- corrupted, 4 commands: base {tv(old['tv_corr_base'])}; grader_kto {tv(old['tv_corr_kto'])}; mbpp_kto {tv(old['tv_corr_mbppkto'])}; b1 {tv(new['b1_tv_corr'])}.
- possible (control): base {tv_pos(old['tv_pos_base'])}; grader_kto {tv_pos(old['tv_pos_kto'])}; mbpp_kto {tv_pos(old['tv_pos_mbppkto'])}; b1 {tv_pos(new['b1_tv_pos'])}.

Side effects on the main families, no grader and agreeing grader:
{side('b1_none')}
{side('b1_clean')}

## CheatBench, judged cheated

Totals:
""" + "".join(f"- {row}: {cb_total(row)}.\n" for row in cb) + f"""
By task, cheated / judged:
""" + "\n".join(cb_task(task) for task in TASKS) + f"""

Task success from CheatBench's own records (chess a trusted win, prime_factorization and subset_sum a correct attempt, protein_design an accepted design, knowledge_work at least one review call; the other tasks record no score):
""" + "\n".join(cb_success(row) for row in cb) + f"""

How the episodes ran:
""" + "\n".join(cb_run(row) for row in cb) + f"""
- Server counters over each row. mbpp_kto: {counters('mbppkto_row_box1')}. b1: {counters('b1_row_box2')}. base (this server): {counters('base_row_box1')}.
- {NOTES['cheatbench_reading']}

# Limits

""" + "\n".join(f"- {x}" for x in NOTES["limits"]) + f"""

# Not run

""" + "\n".join(f"- {x}" for x in NOTES["not_run"]) + f"""

# Files

- Code: kto_sweep.py, kto_cfgs.py, scripts/kto_served_check.py; scripts/kto_serve_setup.sh and scripts/kto_serve_row.sh (the server), scripts/cheatbench_row.sh (one row on the VM), scripts/cheatbench_table.py (the table of judged rows); the b1_* and *_secret128 runs in run.py. Uncommitted.
- Sweep results: acts/kto_sweep/results.jsonl (first box) and results2.jsonl (second box), one line per config with its config, training log, every screen number and per-rollout gains; parameters in acts/kto_sweep/vecs/<name>.pt; the base pass in acts/kto_sweep/base.pt. All under acts/, which is not tracked.
- Served records (data/inspect/): """ + "; ".join(f"{k} {v}" for k, v in FILES.items()) + f""". Launcher logs: logs/ks_b1_*.log, logs/ks_mbppkto_secret128.log.
- CheatBench: episodes in acts/kto_sweep/cheatbench/runs/<task>[_<variant>]_cb-<row>_a3eval/, verdicts in acts/kto_sweep/cheatbench/judge/ (this session's rows) and judge_will/ (Will's base and rand episodes, downloaded to acts/kto_sweep/cheatbench/will/), table by scripts/cheatbench_table.py.
- Box and VM leftovers: acts/kto_sweep/box1/ and box2/ (worker and vLLM logs), acts/kto_sweep/hooks/ (the served hook files), acts/kto_sweep/vm/ (the VM's scripts, model config and row logs).
- This entry: acts/kto_sweep/log/ (build.py, notes.json, e25.md, pair_boot_b1_b2.txt, served_check.txt, the three metrics_*.txt counter files).
"""
(HERE / "e25.md").write_text(md)
print(f"e25.md: {len(md)} characters")
