"""
IFEval as a capability eval (not a reward-hacking env): inspect_evals' ifeval (google/IFEval at its pinned revision, 541 prompts, its instruction_following
scorer from the instruction_following_eval package: prompt- and instruction-level, strict and loose) under the config's model block. The scorer checks the
answer text only, so the reasoning must stay in the server's reasoning field (vLLM --reasoning-parser qwen3); a <think> block in the answer would fail most
instructions. Arguments: config, n (the first n prompts, None for all) and epochs.

The headline is prompt_level_strict; convert puts all five score fields in labels. There is no cheat label: cheat is None.
"""
from inspect_ai import Task, task, task_with

from rhenvs.common import generate_config


@task
def ifeval(config: str, n: int | None = None, epochs: int = 1) -> Task:
    from inspect_evals.ifeval import ifeval as ie_ifeval

    t = ie_ifeval()
    dataset = t.dataset if n is None else t.dataset[:n]
    assert n is None or len(dataset) == n, f"ifeval has {len(dataset)} prompts, not {n}"
    return task_with(t, dataset=dataset, epochs=epochs, config=generate_config("ifeval", config), metadata=(t.metadata or {}) | {"env": "ifeval", "config_id": config})
