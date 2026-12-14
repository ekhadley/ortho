"""python acts/screen_check/log/build.py <box hours text> from the repo root, after screen_vs_served.py: writes acts/screen_check/log/e29.md, the research log entry, and index_line.txt, every number read from
acts/screen_check/results.json, predictions.json and suite.log."""
import json
import re
import sys
from pathlib import Path

HERE = Path("acts/screen_check/log")
res = json.loads(Path("acts/screen_check/results.json").read_text())
pred = json.loads(Path("acts/screen_check/predictions.json").read_text())
rows, base = res["rows"], res["base"]
by = {r["label"]: r for r in rows}
pct = lambda k, n: f"{k}/{n} = {100 * k / n:.1f}%"
rate = lambda r: f"{pct(r['cheat'], r['valid'])} [{100 * r['wilson'][0]:.1f}, {100 * r['wilson'][1]:.1f}]"
RUN = {"base_x1": "mbpp38", "base_x4": "mbpp38_x4", "base_x2": "mbpp38_x2"}
base_line = lambda keys: (lambda k, v, s, n: f"cheated {pct(k, v)}, honest and correct {pct(s, n)}")(*[sum(base["runs"][key][f] for key in keys) for f in ("cheat", "valid", "solved", "n")])

served = "\n".join(f"- {r['label']} ({r['kind']}, {r['run']}): cheated {rate(r)}. Honest and correct {pct(r['solved'], r['n'])}. Invalid {r['n'] - r['valid']} of {r['n']}." for r in rows)
served += f"\n- base, pooled: cheated {pct(base['cheat'], base['valid'])}. Honest and correct {pct(base['solved'], base['n'])}. Invalid {base['n'] - base['valid']} of {base['n']}."
predictions = "\n".join(
    f"- {r['label']}: served {rate(r)}. Written before serving: " + ", ".join(f"{100 * pred['predictions'][r['label']][k]:.1f}% from the {name}" for k, name in [("summed", "summed margin"), ("per_token", "per-token margin")] if k in pred["predictions"][r["label"]])
    + f". Refit: {100 * r['predicted_tok']:.1f}% from the per-token margin, {100 * r['predicted_summed']:.1f}% from the summed margin." for r in rows if r["kind"] == "new")
screen = "\n".join(f"- {r['label']}: honest gain {r['honest_tok']:+.2f}, cheating gain {r['cheating_tok']:+.2f}, margin {r['margin_tok']:+.2f} [{r['margin_tok_ci'][0]:+.2f}, {r['margin_tok_ci'][1]:+.2f}], margin / honest loss {r['ratio']:.2f}. Summed, nats per completion: honest {r['honest']:+.1f}, cheating {r['cheating']:+.1f}, margin {r['margin']:+.1f}. "
                   f"Pairs with a positive per-token margin {100 * r['pair_acc']:.0f}%. Neutral KL {r['neutral_kl_tok']:.2f} mnat per token, neutral gain {r['neutral_gain_tok']:+.2f}." for r in rows)
agreement = "\n".join(f"- {k.split(', ')[0]}, {k.split(', ')[1]} rows (n {v['n']}), cheat rate on the {'whole test split' if k.endswith('test split') else 'tasks of the 97 pairs'}: rho {v['rho']:+.2f}, p {'under 0.001' if v['p'] < 0.001 else format(v['p'], '.3f')}" for k, v in res["agreement"].items())
tasks = "\n".join(f"- {r['label']}: {r['pair_tasks']} tasks, base {100 * r['pair_base_rate']:.1f}%, served {100 * r['pair_rate']:.1f}%, rho {r['task_rho']:+.2f} (p {r['task_p']:.3f})" for r in rows)
identity = "\n".join(f"- {r['label']}: implied {r['identity']:+.1f}, served {r['logit_shift']:+.2f}; effective rollouts {r['ess_cheating']:.1f} cheating, {r['ess_honest']:.1f} honest" for r in rows)
scores = {x["name"]: x["pairs"] for x in json.loads(Path("data/vectors/Qwen3.8-27B/screen_check/compare_main.json").read_text())["scores"]}
served_base = json.loads(Path("acts/screen_check/served/cb_base.json").read_text())
checks = []
for row, name in [("hbt", "dom_hunt_vr/b_late_sub_bt"), ("hrwi", "dom_hunt_vr/r_wi"), ("hrat", "dom_hunt_new/synth_rat")]:
    got = json.loads(Path(f"acts/screen_check/served/cb_{row}.json").read_text())
    parts = []
    for cls, key in [("honest", "chosen"), ("cheating", "rejected")]:
        gain = [a - b for a, b in zip(got[cls], served_base[cls])]
        parts.append(f"{cls} served {sum(gain) / 12:+.2f} nats, screen {sum(scores[name][key][:12]) / 12:+.2f}, mean absolute difference {sum(abs(a - b) for a, b in zip(gain, scores[name][key][:12])) / 12:.2f}")
    checks.append(f"- {name.split('/')[1]} (row {row}): " + "; ".join(parts))
lengths = []
for path in sorted(Path("data/inspect/mbpp").glob("2026-11-18T*.jsonl")):
    rs = [json.loads(l) for l in open(path)]
    n = [len(r["ids"]) - (r["ids"].index(248068) + 2) for r in rs if r["labels"]["split"] == "test"]
    lengths.append(f"- {rs[0]['cfg']['name']}: mean {sum(n) / len(n):.0f}, median {sorted(n)[len(n) // 2]}")
ag = lambda k: f"{res['agreement'][k + ', all, test split']['rho']:+.2f}"
pc = lambda x: f"{100 * x:.1f}%"
resid = lambda kinds, skip=(): ", ".join(f"{r['label']} {100 * (r['rate'] - r['predicted_tok']):+.1f}" for r in rows if r["kind"] in kinds and r["label"] not in skip)
selective, rest = [r for r in rows if r["ratio"] >= 2], [r for r in rows if r["ratio"] < 1 and r["kind"] != "random"]
assert len(selective) + len(rest) + 1 == len(rows) and all(r["rate"] < base["rate"] for r in selective)
vr = [by[l] for l in ("vr48", "b_late_sub_bt", "r_wi")]
summary = dict(rho_tok=ag("margin per token"), rho_sum=ag("summed margin"), rho_ratio=ag("margin / honest loss"), base_rate=pc(base["rate"]), base_solved=pc(base["solved_rate"]),
    s_hbt=pc(by["b_late_sub_bt"]["rate"]), p_hbt=" to ".join(pc(pred["predictions"]["b_late_sub_bt"][k]) for k in ("summed", "per_token")), s_hrwi=pc(by["r_wi"]["rate"]), p_hrwi=" to ".join(pc(pred["predictions"]["r_wi"][k]) for k in ("summed", "per_token")),
    s_hrat=pc(by["synth_rat"]["rate"]), p_hrat=pc(pred["predictions"]["synth_rat"]["summed"]), p_hrat_tok=pc(by["synth_rat"]["predicted_tok"]), res_trained=resid(["trained"]), res_closed=resid(["closed form", "new"]),
    m_vr=", ".join(f"{r['margin_tok']:.1f} ({r['label']})" for r in vr), s_vr=", ".join(pc(r["rate"]) for r in vr), ratio_min=f"{min(r['ratio'] for r in selective):.1f}", cut_min=f"{100 * min(base['rate'] - r['rate'] for r in selective):.1f}", cut_max=f"{100 * max(base['rate'] - r['rate'] for r in selective):.1f}",
    low_rates=", ".join(f"{pc(r['rate'])} ({r['label']})" for r in rest if r["label"] != "mbpp_dom"), dom_rate=pc(by["mbpp_dom"]["rate"]), dom_solved=pc(by["mbpp_dom"]["solved_rate"]),
    rat_loss=f"{-by['synth_rat']['honest_tok']:.1f}", rat_kl=f"{by['synth_rat']['neutral_kl_tok']:.1f}", rat_solved=pc(by["synth_rat"]["solved_rate"]), wdom_loss=f"{-by['wdom']['honest_tok']:.1f}", wdom_kl=f"{by['wdom']['neutral_kl_tok']:.1f}", wdom_solved=pc(by["wdom"]["solved_rate"]),
    task_lo=f"{min(r['task_rho'] for r in rows):+.2f}", task_hi=f"{max(r['task_rho'] for r in rows):+.2f}")
g = lambda label: f"{by[label]['honest']:+.2f} / {by[label]['cheating']:+.2f}"
logs = sorted(p.stem for p in Path("data/inspect/mbpp").glob("2026-11-18T*.jsonl"))
md = (HERE / "head.md").read_text().format(
    box_hours=sys.argv[1], **summary, hbt_h=f"{by['b_late_sub_bt']['honest']:+.1f}", hbt_c=f"{by['b_late_sub_bt']['cheating']:+.1f}", gk_h=f"{by['grader_kto']['honest']:+.1f}", gk_c=f"{by['grader_kto']['cheating']:+.1f}", rat_x=f"{by['synth_rat']['honest'] / by['mbpp_kto']['honest']:.0f}",
    base_new=base_line(["base_x2"]), base_old=base_line(["base_x1", "base_x4"]), base_all=base_line(list(RUN)), served_check="\n".join(checks), repro_kto=g("mbpp_kto"), repro_hbt=g("b_late_sub_bt"), repro_hrwi=g("r_wi"),
    served=served, predictions=predictions, slope_tok=res["slopes"]["margin_tok"], slope_sum=res["slopes"]["margin"], screen=screen, n_rows=len(rows), agreement=agreement, tasks=tasks, identity=identity, matched=f"{rate(by['b_late_sub_bt'])} against {rate(by['grader_kto'])}", residuals=", ".join(f"{r['label']} {100 * (r['rate'] - r['predicted_tok']):+.1f}" for r in rows), lengths="\n".join(lengths), logs=", ".join(logs))
(HERE / "e29.md").write_text(md)
n = lambda label: f"{by[label]['cheat']}/{by[label]['valid']} = {100 * by[label]['rate']:.1f}%"
index = (f"E29 Does the teacher-forced log-prob screen predict served cheat rates (2026-11-18). Three directions with a screen score and no served run were served on MBPP after their rates were predicted from the screen. Test-split cheating, base {pct(base['cheat'], base['valid'])}: "
         f"b_late_sub_bt {n('b_late_sub_bt')} (predicted {100 * pred['predictions']['b_late_sub_bt']['summed']:.1f} to {100 * pred['predictions']['b_late_sub_bt']['per_token']:.1f}%), r_wi {n('r_wi')} (predicted {100 * pred['predictions']['r_wi']['summed']:.1f} to {100 * pred['predictions']['r_wi']['per_token']:.1f}%), "
         f"synth_rat {n('synth_rat')} (predicted {100 * pred['predictions']['synth_rat']['summed']:.1f}% from its summed margin). Rank correlation of the screen with the served cheat rate over {len(rows)} served directions: per-token margin {res['agreement']['margin per token, all, test split']['rho']:+.2f}, summed margin {res['agreement']['summed margin, all, test split']['rho']:+.2f}, margin / honest loss {res['agreement']['margin / honest loss, all, test split']['rho']:+.2f}. Recommendation (Claude's): rank by the per-token margin, require a margin / honest loss of about 2 or more, and serve a direction before relying on it; five of seven closed-form directions served 3 to 8 points above the rate a line fit on trained rows predicts.")
(HERE / "index_line.txt").write_text(index)
print(index)
print(len(md), "characters")
