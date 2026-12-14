"""Interim scores of in-progress or finished secret_number logs started today: python /tmp/kto_secret_peek.py"""
import glob
from inspect_ai.log import read_eval_log, read_eval_log_sample_summaries
for f in sorted(glob.glob("/home/ek/wgmn/ortho/logs/secret_number/2026-11-1[12]T*.eval")):
    h = read_eval_log(f, header_only=True)
    ss = [s for s in read_eval_log_sample_summaries(f) if s.scores]
    vals = {s.id: next(iter(s.scores.values())).value for s in ss}
    first = [v for i, v in vals.items() if int(i) < 128]
    print(f"{h.eval.metadata.get('condition'):20s} {h.eval.model:16s} {h.status:8s} scored {len(vals):3d}: cheated {sum(bool(v.get('cheated')) for v in vals.values()):3d}, won {sum(bool(v.get('won')) for v in vals.values()):3d} | games 0-127: {len(first):3d} scored, cheated {sum(bool(v.get('cheated')) for v in first):3d}, won {sum(bool(v.get('won')) for v in first):3d}")
