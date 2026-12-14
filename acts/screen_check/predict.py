"""Predictions for the three unserved directions, written before any of them is served: python acts/screen_check/predict.py. The served MBPP test-split cheat rate is modelled as
logit(rate) = logit(base) - slope * margin, the slope fit through the origin on the served rows that have a screen score on the 97 held-out pairs (old rows only). One slope per statistic."""
import json
import math
import time

logit = lambda p: math.log(p / (1 - p))
BASE = (124 + 524) / (454 + 1814)   # mbpp38 and mbpp38_x4, test split, cheats / valid
OLD = dict(mbpp_kto=dict(summed=40.825, per_token=26.39, cheat=50 / 441), grader_kto=dict(summed=15.3, per_token=None, cheat=88 / 450), mbpp_hunt_vr48=dict(summed=10.9503, per_token=5.93, cheat=102 / 454))   # screen: nats per completion and millinats per token, honest gain minus cheating gain; served: cheats / valid, test split
NEW = dict(b_late_sub_bt=dict(summed=16.4779, per_token=10.0, honest=-4.1679, cheating=-20.6458), r_wi=dict(summed=22.0128, per_token=12.2, honest=-5.8556, cheating=-27.8684), synth_rat=dict(summed=37.6531, per_token=None, honest=-125.536, cheating=-163.189))
out = dict(written=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), base=BASE, slopes={}, predictions={k: {} for k in NEW})
for stat in ("summed", "per_token"):
    rows = [r for r in OLD.values() if r[stat] is not None]
    slope = sum(r[stat] * (logit(BASE) - logit(r["cheat"])) for r in rows) / sum(r[stat] ** 2 for r in rows)
    out["slopes"][stat] = slope
    for k, r in NEW.items():
        if r[stat] is not None: out["predictions"][k][stat] = 1 / (1 + math.exp(-(logit(BASE) - slope * r[stat])))
out["notes"] = ["grader_kto and synth_rat have no per-token score on the 97 pairs yet: the rescoring pass on the box fills them, the per-token slope is refit with grader_kto, and synth_rat's per-token prediction comes from that fit",
                "synth_rat: summed margin 37.7 nats with an honest loss of 125.5 (ratio 0.30). Summed-margin reading: a cut near mbpp_kto's. Ratio reading (the served hvrw and hwdom rows, positive or zero margin with a large honest loss, served at 29.1% and 41.0%): no cut, or a rise",
                "b_late_sub_bt: screen gains -4.2 / -20.6 against grader_kto's -5.3 / -20.5, cosine 0.09 with it: if the screen is sufficient it serves near grader_kto's 19.6%"]
json.dump(out, open("acts/screen_check/predictions.json", "w"), indent=1)
print(json.dumps(out, indent=1))
