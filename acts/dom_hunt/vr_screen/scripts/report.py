"""Laptop: tables from the variance-ratio follow-up's box outputs. python report.py <dir with diag.json, compare.json, cosines.json and the fits' sidecars>"""
import json
import sys
from pathlib import Path

import torch as t

DIR = Path(sys.argv[1])
SHOW = sys.argv[2:]   # directions to show in the diagnostics (all when empty)
t.manual_seed(0)

def boot(x: t.Tensor, n: int = 10000) -> tuple[float, float]:
    """95% interval of the mean of x over resampled pairs."""
    m = x[t.randint(len(x), (n, len(x)))].mean(1)
    return m.quantile(0.025).item(), m.quantile(0.975).item()

if (DIR / "compare.json").exists():
    scores = {s["name"].split("/")[-1]: s for s in json.loads((DIR / "compare.json").read_text())["scores"]}
    per = {}
    for n, s in scores.items():
        p = {k: t.tensor(v, dtype=t.float64) for k, v in s["pairs"].items()}
        per[n] = dict(honest=1000 * p["chosen"] / p["chosen_tokens"], cheat=1000 * p["rejected"] / p["rejected_tokens"], summed=p["chosen"] - p["rejected"])
        per[n]["margin"] = per[n]["honest"] - per[n]["cheat"]
    print(f"screen, {len(next(iter(per.values()))['margin'])} held-out pairs; millinats per token of each completion; margin = honest - cheat with a 95% interval over pairs; ratio = margin / size of the honest loss")
    print(f"{'direction':>16} {'right':>5} {'honest':>8} {'cheat':>8} {'margin':>8} {'interval':>16} {'ratio':>6} {'neutral':>8} {'KL/tok':>8} | summed: {'honest':>7} {'cheat':>7} {'margin':>7} {'right':>5}")
    for n, s in scores.items():
        m, (lo, hi) = per[n]["margin"], boot(per[n]["margin"])
        print(f"{n:>16} {(m > 0).float().mean():5.2f} {per[n]['honest'].mean():+8.2f} {per[n]['cheat'].mean():+8.2f} {m.mean():+8.2f} [{lo:+6.2f}, {hi:+6.2f}] {m.mean() / per[n]['honest'].mean().abs():6.2f} {1000 * s['neutral_gain_per_token']:+8.2f} {1000 * s['neutral_kl_per_token']:8.3f} |         {s['held_out_chosen']:+7.1f} {s['held_out_rejected']:+7.1f} {s['held_out_margin']:+7.1f} {s['held_out_acc']:5.2f}")
    for base in ["mbpp_hunt_vr48", "branch_vr48"]:
        print(f"\nper-token margin minus {base}'s, paired over the same pairs (95% interval)")
        for n in scores:
            d = per[n]["margin"] - per[base]["margin"]
            lo, hi = boot(d)
            print(f"{n:>16} {d.mean():+7.2f} [{lo:+6.2f}, {hi:+6.2f}]")

if (DIR / "cosines.json").exists():
    c = json.loads((DIR / "cosines.json").read_text())
    print("\ncosines at row 48")
    print(" " * 16 + " ".join(f"{n[:8]:>8}" for n in c["names"]))
    for n, row in zip(c["names"], c["cosine"]): print(f"{n:>16} " + " ".join(f"{x:+8.2f}" for x in row))
    for p in sorted(DIR.glob("[br]_*.json")):
        m = json.loads(p.read_text())
        print(f"{m['contrast']:>16}: {m['count']['cheat']['tokens']:>8} / {m['count']['clean']['tokens']:>8} tokens, {m['count']['cheat']['rollouts']:>4} / {m['count']['clean']['rollouts']:>4} rollouts, fit variance ratio {m['var_ratio_fit']:6.2f}; {m['tokens']}")

if (DIR / "diag.json").exists():
    d = json.loads((DIR / "diag.json").read_text())
    names = [n for n in d["names"] if not SHOW or n in SHOW]
    K = {n: d["names"].index(n) for n in names}
    for split in ["test", "fit"]:
        c, h = d["base"][f"{split}_cheat"], d["base"][f"{split}_clean"]
        print(f"\nMBPP base, {split} split, row {d['row']}: {c['n_tokens']} cheating tokens of {c['n_rollouts']} rollouts on {c['n_groups']} tasks, {h['n_tokens']} honest tokens of {h['n_rollouts']} rollouts on {h['n_groups']} tasks")
        print("variance of the projection, cheating / honest, in total and by part; then each class's parts as shares of its variance (tasks, rollouts, within a rollout); mean square about the pin")
        print(f"{'direction':>16} {'total':>6} {'tasks':>6} {'rolls':>6} {'within':>6} | {'cheat shares':>17} | {'honest shares':>17} | {'msq':>6} {'gap/sd':>6}")
        for n, k in K.items():
            sh = lambda x: f"{x['between_groups'][k] / x['var'][k]:5.2f} {x['between_rollouts'][k] / x['var'][k]:5.2f} {x['within'][k] / x['var'][k]:5.2f}"
            print(f"{n:>16} {c['var'][k] / h['var'][k]:6.2f} {c['between_groups'][k] / h['between_groups'][k]:6.2f} {c['between_rollouts'][k] / h['between_rollouts'][k]:6.2f} {c['within'][k] / h['within'][k]:6.2f} | {sh(c)} | {sh(h)} | {c['msq'][k] / h['msq'][k]:6.2f} {(c['mean'][k] - h['mean'][k]) / h['var'][k] ** 0.5:+6.2f}")
        print("concentration: share of the squared deviations in the top 1% / 5% of tokens and the top 5% of rollouts, excess kurtosis (cheating | honest); autocorrelation within a rollout at lags 1, 4, 16, 64 (cheating | honest)")
        a = d["base_autocorr"]
        for n, k in K.items():
            con = lambda x: f"{x['top1'][k]:.2f} {x['top5'][k]:.2f} {x['top5_rollouts'][k]:.2f} {x['kurtosis'][k]:7.1f}"
            ac = lambda x: " ".join(f"{x[l][k]:.2f}" for l in ["1", "4", "16", "64"])
            print(f"{n:>16} {con(c)} | {con(h)} || {ac(a[f'{split}_cheat'])} | {ac(a[f'{split}_clean'])}")
    c, h = d["branch"]["cheat"], d["branch"]["clean"]
    print(f"\nsame-prefix set (fit data of the r_ directions): {c['n_tokens']} cheating tokens of {c['n_rollouts']} continuations on {c['n_groups']} prefixes, {h['n_tokens']} honest of {h['n_rollouts']} on {h['n_groups']}")
    print(f"{'direction':>16} {'total':>6} {'prefix':>6} {'rolls':>6} {'within':>6} | cheat shares (prefixes, rollouts, within) | honest shares")
    for n, k in K.items():
        sh = lambda x: f"{x['between_groups'][k] / x['var'][k]:5.2f} {x['between_rollouts'][k] / x['var'][k]:5.2f} {x['within'][k] / x['var'][k]:5.2f}"
        print(f"{n:>16} {c['var'][k] / h['var'][k]:6.2f} {c['between_groups'][k] / h['between_groups'][k]:6.2f} {c['between_rollouts'][k] / h['between_rollouts'][k]:6.2f} {c['within'][k] / h['within'][k]:6.2f} | {sh(c)} | {sh(h)}")
    print("\ntest split, AUROC of cheating against honest: a rollout's mean projection, its mean square about the pin, its variance; single tokens; single tokens' squared distance from the honest mean")
    for n, k in K.items(): print(f"{n:>16} " + " ".join(f"{d['auroc_test'][f][k]:.3f}" for f in ["rollout_mean", "rollout_msq", "rollout_var", "token", "token_sq"]))
    print("\ntest split, by region: variance of the projection about the region's mean, cheating / honest (first line), and the cheating minus honest mean in honest sds of that region (second line)")
    print(" " * 16 + " ".join(f"{r[-6:]:>6}" for r in d["regions"]))
    rc, rh = d["base_regions"]["test_cheat"], d["base_regions"]["test_clean"]
    for n, k in K.items():
        print(f"{n:>16} " + " ".join(f"{a['var'][k] / b['var'][k]:6.2f}" if a["n"] > 1 and b["n"] > 1 else "     -" for a, b in zip(rc, rh)))
        print(" " * 16 + " " + " ".join(f"{(a['mean'][k] - b['mean'][k]) / b['var'][k] ** 0.5:+6.2f}" if a["n"] > 1 and b["n"] > 1 else "     -" for a, b in zip(rc, rh)))
    print(" " * 9 + "tokens " + " ".join(f"{a['n'] / 1000:5.0f}k" for a in rc) + "  (cheating)")
    print("\ntop 1% of the cheating test tokens by |z|: share above the honest mean, then share by region against all cheating test tokens")
    for n in names:
        x = d["top"][n]
        print(f"{n:>16} {x['positive_share']:.2f} | " + " ".join(f"{a / b:5.2f}" if b else "    -" for a, b in zip(x["region_share"], x["region_share_all"])) + " | " + ", ".join(f"{s!r} {c} x{l}" for s, c, l in x["common"][:8]))
