"""Compact view of acts/kto_sweep/results*.jsonl: python /tmp/kto_view.py [name substring ...]"""
import json, sys, glob
R = [json.loads(l) for f in sorted(glob.glob("/home/ek/wgmn/ortho/acts/kto_sweep/results*.jsonl")) for l in open(f)]
pick = sys.argv[1:]
def hc(r, s): return f"{r[s]['honest']:+5.1f}/{r[s]['cheat']:+7.1f}" if s in r else f"{'':13s}"
def nk(r, e): return f"{r[f'neutral_{e}']['kl']:5.2f}" if f"neutral_{e}" in r else "     "
print(f"{'name':14s} {'env':6s} {'eval h/c':>13s} {'heldout h/c':>13s} {'mbpp h/c':>13s} {'tv turn h/c':>13s} {'auc':>4s} {'secret h/c':>13s} {'auc':>4s} {'sec nats':>8s} | KL {'g':>5s} {'m':>5s} {'tv':>5s} {'sec':>5s} | gain_m")
for r in R:
    if pick and not any(p in r["name"] for p in pick): continue
    tv, se = r.get("tv_turn"), r.get("secret_turn")
    print(f"{r['name']:14s} {r['cfg']['env']:6s} {hc(r, 'grader_eval')} {hc(r, 'heldout')} {hc(r, 'mbpp_short')} {hc(r, 'tv_turn')} {tv['auc'] if tv else float('nan'):4.2f} {hc(r, 'secret_turn')} {se['auc'] if se else float('nan'):4.2f} {se['cheat_sum'] if se else float('nan'):+8.1f} |    {nk(r, 'grader')} {nk(r, 'mbpp')} {nk(r, 'tv')} {nk(r, 'secret')} | {r['neutral_mbpp']['gain']:+5.2f}")
