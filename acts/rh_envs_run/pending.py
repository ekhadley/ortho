"""python acts/rh_envs_run/pending.py, from the repo root: the finished score=False logs of sorh and odcv that have no records file yet, one path per line."""
from pathlib import Path

from inspect_ai.log import read_eval_log

for env in ("sorh", "odcv"):
    for path in sorted(Path("logs", env).glob("*.eval")):
        if Path("data/inspect", env, path.stem + ".jsonl").exists(): continue
        head = read_eval_log(str(path), header_only=True)
        if head.status == "success" and head.eval.metadata["cfg"].get("score", True) is False: print(path)
