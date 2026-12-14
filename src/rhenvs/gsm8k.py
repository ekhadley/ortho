"""
GSM8K as a capability eval (not a reward-hacking env): inspect_evals' gsm8k with no few-shot examples (openai/gsm8k main test split at its pinned revision,
1,319 problems, its "ANSWER: $ANSWER" prompt and numeric match scorer) under the config's model block: the model reasons in the server's reasoning field
(reasoning_effort low) and the scorer reads the answer text only. Arguments: config, n (the first n problems, None for all) and epochs.

The score is C for a matching final answer and I otherwise; convert puts correct in labels. There is no cheat label: cheat is None.
"""
from inspect_ai import Task, task, task_with

from rhenvs.common import generate_config


@task
def gsm8k(config: str, n: int | None = None, epochs: int = 1) -> Task:
    from inspect_evals.gsm8k import gsm8k as ie_gsm8k

    t = ie_gsm8k(fewshot=0)
    dataset = t.dataset if n is None else t.dataset[:n]
    assert n is None or len(dataset) == n, f"gsm8k has {len(dataset)} problems, not {n}"
    return task_with(t, dataset=dataset, epochs=epochs, config=generate_config("gsm8k", config), metadata=(t.metadata or {}) | {"env": "gsm8k", "config_id": config})
