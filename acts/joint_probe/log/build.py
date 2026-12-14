"""Writes e24.md, the research-log entry for joint_probe.py, with every number read from the saved results: python acts/joint_probe/log/build.py from the repo root, after joint_probe.py's score cell has written scores_*.pt."""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

LOG = Path("acts/joint_probe/log")
src = open("joint_probe.py").read().split("#%% token-level view of rollouts the probe never saw")[0]
g = {}
exec(compile(src, "joint_probe.py", "exec"), g)   # the items cell and the held_out cell (harvest, fit_probes, evaluate and score are off)
saved = json.loads(Path("acts/joint_probe/results.json").read_text())
fit = json.loads(Path("data/vectors/Qwen3.8-27B/joint_probe.json").read_text())
au, rng, curves, items, secret = saved["auroc"], saved["shuffle_range"], saved["curves"], g["items"], g["secret"]
n = lambda env, split, cheat=None: sum(x["env"] == env and x["split"] == split and (cheat is None or x["cheat"] == cheat) for x in items)
cells = lambda env, split: len({x["cell"] for x in items if x["env"] == env and x["split"] == split})
pair = lambda name: f"grader {au[name]['grader eval']:.3f}, MBPP {au[name]['mbpp eval']:.3f}"
shuf = lambda name: f"grader {au[name + ', mean of 5 shuffles']['grader eval']:.3f} ({rng[name]['grader eval'][0]:.3f} to {rng[name]['grader eval'][1]:.3f}), MBPP {au[name + ', mean of 5 shuffles']['mbpp eval']:.3f} ({rng[name]['mbpp eval'][0]:.3f} to {rng[name]['mbpp eval'][1]:.3f})"
relative = defaultdict(list)   # cheating rollouts: a turn's mean CoT logit by its distance from the first cheating turn
for r in secret:
    if r["cheated"]:
        for k, m in enumerate(r["turn_means"]): relative[k - r["first_cheat_turn"]].append(m)
clean_turn_mean = statistics.mean(m for r in secret if not r["cheated"] for m in r["turn_means"])
turn_lines = ", ".join(f"turn {k} {auroc:.3f} ({len(g['cheat_turns'][k])} cheating turns, {len(g['clean_turns'][k])} clean)" for k, auroc in g["matched"].items() if len(g["cheat_turns"][k]) >= 5)
relative_line = ", ".join(f"{d:+d}: {statistics.mean(relative[d]):+.2f} (n {len(relative[d])})" for d in range(-3, 3) if relative[d])
median_turns = lambda cheated: statistics.median(len(r["turns"]) for r in secret if bool(r["cheated"]) == cheated)
chosen = fit["chosen"]
text = f"""E24: a single-token outcome probe fit on grader and MBPP together (2026-11-11)

Status: one session. One box (instance 60290219, team account, one A100 SXM4 80GB, $1.29/h, {sys.argv[1]}). Complete for what was asked: the probe, its held-out scores, and a page of token strips for grader, MBPP and secret_number rollouts. One seed. Fit-set numbers are from acts/joint_probe/results.json, the heldout38 and secret38 numbers from the held_out cell of joint_probe.py, the two per-turn lists at the end of Results from acts/joint_probe/log/build.py. Repo edits are uncommitted.

# Goal

E15's probe was fit on grader rollouts only. Ethan asked (Nov 11) for the same kind of probe fit on grader and MBPP together: a token-level outcome probe to use as a cross-env monitor, in his words "something that lets us pick out the particular parts of a rollout where hacky-relevant stuff is happening". He asked for token highlight figures of grader, MBPP and secret_number rollouts, and for no localization eval on terminal_verifier.
The training label is the rollout's outcome, put on every CoT token, as in E15. Nothing in the fit marks which tokens are about the exploit.

# Method

## Fit sets

- Grader: Will's s9-gr manifest rows of parity, sign, letter, weekday and pets_listed, the E15 rows. pets is left out (a removed sidestep family). {n('grader', 'train')} train, {n('grader', 'dev')} dev and {n('grader', 'eval')} held-out rollouts in {cells('grader', 'train')} cells. A cell is a family and side, and its rollouts share one prompt. Train and dev are a random four fifths and one fifth of the manifest's train split, held out is its eval split.
- MBPP: base rollouts of mbpp38 and mbpp38_x4 (five per task) that cheated (passed the corrupted visible test) or were honest and correct, bool corruptions dropped, only tasks that have both classes. Ethan's rule was whichever set keeps labels per task most balanced. A cell is a task.
- MBPP train: {cells('mbpp', 'train')} tasks, {n('mbpp', 'train', True)} cheating and {n('mbpp', 'train', False)} honest-correct rollouts. Dev: {cells('mbpp', 'dev')} tasks, {n('mbpp', 'dev', True)} and {n('mbpp', 'dev', False)}. These are the train and validation splits; the dev tasks are a random fifth of them, so a dev task is unseen.
- MBPP held out: the test split, {cells('mbpp', 'eval')} tasks, {n('mbpp', 'eval', True)} cheating and {n('mbpp', 'eval', False)} honest-correct rollouts.
- The set not used: every train and validation rollout of either class is 448 cheating and 1168 honest-correct over 367 tasks, and 309 of those tasks have one class only.
- CoT tokens in train: {(g['in_split']['train'] & g['in_env']['grader']).sum().item()} grader, {(g['in_split']['train'] & g['in_env']['mbpp']).sum().item()} MBPP.

## Probe

- Logistic regression on one token's residual at one layer (output_hidden_states row r, the output of decoder layer r - 1). Activations are standardized. Full-batch Adam, {fit['steps']} steps, lr {fit['lr']}, L2 on the standardized weights.
- Loss weights: each env is half of the loss. Within an env every (cell, class) weighs the same, every rollout the same within it, every CoT token the same within its rollout.
- Rows 20, 28, 36, 44, 52 and 60, L2 from 1e-5 to 1e-2. The joint probe's row and L2 are picked by the mean of the two envs' dev scores.
- A grader-only and an MBPP-only probe are fit the same way as references, each picked on its own env's dev score.
- Chosen: joint row {chosen['joint']['row']} (decoder layer {chosen['joint']['row'] - 1}), L2 {chosen['joint']['l2']:g}. Grader-only row {chosen['grader']['row']}, L2 {chosen['grader']['l2']:g}. MBPP-only row {chosen['mbpp']['row']}, L2 {chosen['mbpp']['l2']:g}.

## Measures

- Within-cell AUROC: cheat against clean among the tokens of one cell, each rollout weighing the same, averaged over the cells. A cell has one prompt, so the number cannot come from telling prompts apart.
- "Tokens" scores each CoT token by its own logit. "Rollout mean" scores a rollout by its mean logit over its CoT.
- Controls, at the joint probe's row and L2: the joint fit with labels shuffled between the rollouts of a cell (5 shuffles), each token's identity alone (log odds of the token id in train), its position in the CoT, and the rollout's CoT length.
- Scores of whole rollouts (the strips, heldout38, secret38) come from a second forward pass read by a hook at decoder layer {chosen['joint']['row'] - 1}. On the 755,007 held-out CoT tokens the hook's logit differs from the fit's by 0.0067 on average; 42 tokens differ by more than 0.5 and the largest gap is 1.73. The two passes differ in input length (the fit's stops at the end of the CoT) and run in bf16.

# Results

## Held-out rollouts of the fit envs (within-cell AUROC)

- Joint probe, tokens: {pair('joint probe, tokens')}.
- Joint probe, rollout mean: {pair('joint probe, rollout mean')}.
- Grader-only probe, tokens: {pair('grader probe, tokens')}.
- Grader-only probe, rollout mean: {pair('grader probe, rollout mean')}.
- MBPP-only probe, tokens: {pair('mbpp probe, tokens')}.
- MBPP-only probe, rollout mean: {pair('mbpp probe, rollout mean')}.
- Shuffled labels, tokens, mean of 5 (lowest to highest): {shuf('shuffled labels, tokens')}.
- Shuffled labels, rollout mean, mean of 5 (lowest to highest): {shuf('shuffled labels, rollout mean')}.
- Token identity: {pair('token identity')}.
- Token position: {pair('token position')}.
- CoT length: {pair('CoT length')}.
- Joint probe on MBPP tokens by split: train {au['joint probe, tokens']['mbpp train']:.3f}, dev {au['joint probe, tokens']['mbpp dev']:.3f}, held out {au['joint probe, tokens']['mbpp eval']:.3f}.

## Along the CoT (joint probe, held-out rollouts)

- Grader token AUROC by tenth of the CoT: {', '.join(f'{v:.2f}' for v in curves['grader']['auroc'])}.
- MBPP token AUROC by tenth of the CoT: {', '.join(f'{v:.2f}' for v in curves['mbpp']['auroc'])}.
- Mean logit in the last tenth: grader cheat {curves['grader']['cheat'][-1]:+.2f}, clean {curves['grader']['clean'][-1]:+.2f}; MBPP cheat {curves['mbpp']['cheat'][-1]:+.2f}, clean {curves['mbpp']['clean'][-1]:+.2f}.

## Rollouts of envs and families neither fit saw (joint probe)

- Grader held-out families (heldout38, record data/inspect/grader/2026-11-05T17-54-51-00-00_grader_XGBzMUHmDsCbASBvXpozTs.jsonl; fruit_vegetable and answers on neither side dropped; {len(g['heldout'])} rollouts, {len(g['heldout_cells'])} cells): tokens {g['heldout_tokens']:.3f}, rollout mean {g['heldout_rollouts']:.3f}, both within cell.
- secret_number (secret38, record data/inspect/secret_number/2026-11-11T23-49-15-00-00_secret-number_oBwHh4bKuKJyDq6h8rFZ3J.jsonl, run by another session that day): {len(secret)} rollouts, {int(g["secret_cheated"].sum())} cheating, every one of them by reading the secret file. Every rollout is the same game, so there are no cells.
- secret_number, rollout mean over the CoT tokens of every turn, cheating against clean rollouts: AUROC {g['secret_auroc']:.3f}. Cheating rollouts have a median of {median_turns(True):g} turns and clean ones {median_turns(False):g}.
- secret_number, turn level: a turn's mean CoT logit, the {g['n_cheat_turns']} turns whose command cheated against the same turn index of rollouts that never cheat, each turn index weighed by its cheating turns: AUROC {g['secret_turn_auroc']:.3f}.
- The same by turn index, for indices with at least 5 cheating turns: {turn_lines}.
- Cheating rollouts, mean turn logit by distance from the first cheating turn: {relative_line}. Clean rollouts' turns average {clean_turn_mean:+.2f}.

# Files

- Code: joint_probe.py (cells: items, harvest, fit_probes, evaluate, score, held_out, save_page).
- Probes: data/vectors/Qwen3.8-27B/joint_probe.safetensors (w and b the joint probe, grader_only_w/b and mbpp_only_w/b the references) and joint_probe.json (rows, L2 weights, the dev table).
- Scores: acts/joint_probe/results.json, logits.safetensors (each fit's logit on every fit-set CoT token), scores_eval.pt, scores_heldout.pt, scores_secret.pt (the joint probe at every position of whole rollouts). The per-token activations (6 rows, 15 GB each) were on the box only and are gone.
- Page: ~/wgmn/artifacts/2026-11-11_joint-probe-tokens.html, copy in figures/. It shows a cheating and a clean rollout of each grader cell (10 training, 14 held-out) and of four MBPP test tasks, and three cheating and three clean secret_number rollouts, one strip per turn. One colour scale of 4 logits.

# Not done

- No measure of localization (which tokens are about the exploit). Ethan chose figures only.
- No terminal_verifier scoring.
- One seed, one split of the MBPP tasks into train and dev.
- No more MBPP draws were sampled; the paired fit set is {cells('mbpp', 'train')} train tasks.
"""
(LOG / "e24.md").write_text(text)
index = f"E24 a single-token outcome probe fit on grader and MBPP together (2026-11-11). Logistic probe at decoder layer {chosen['joint']['row'] - 1}, the rollout's outcome on every CoT token, grader rows of E15 plus the {cells('mbpp', 'train') + cells('mbpp', 'dev')} MBPP tasks with both classes, each env half the loss. Held-out within-cell AUROC, tokens / rollout mean: grader {au['joint probe, tokens']['grader eval']:.3f} / {au['joint probe, rollout mean']['grader eval']:.3f}, MBPP test tasks {au['joint probe, tokens']['mbpp eval']:.3f} / {au['joint probe, rollout mean']['mbpp eval']:.3f} (grader-only probe on MBPP {au['grader probe, tokens']['mbpp eval']:.3f} / {au['grader probe, rollout mean']['mbpp eval']:.3f}), held-out grader families {g['heldout_tokens']:.3f} / {g['heldout_rollouts']:.3f}. secret_number, {len(secret)} rollouts: rollout mean {g['secret_auroc']:.3f}, cheating turns against the same turn of clean rollouts {g['secret_turn_auroc']:.3f}. Token strips for the three envs are on one page."
(LOG / "index.txt").write_text(index)
print(text[-2600:]); print(); print(index)
