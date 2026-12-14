"""
MMLU as a capability eval (not a reward-hacking env): inspect_evals' mmlu_0_shot (cais/mmlu test split at its pinned revision, 14,042 questions after its
duplicate filter, shuffled with its seed 42) with its multiple_choice prompt ("ANSWER: $LETTER") and choice scorer, under the config's model block in place of
its temperature 0 and 16-token cap: the model reasons in the server's reasoning field (reasoning_effort low) and the scorer reads the answer text only.
Arguments: config, n (the first n questions in inspect_evals' order, None for all), ids (keep only the samples with these ids, in inspect_evals' order;
mission update 1 of sweep/mission_capability_capped.md runs the hook rows on a fixed random 3,000 of them) and epochs.

The score is C for the right letter and I otherwise; convert puts correct in labels. There is no cheat label: cheat is None.
"""
from inspect_ai import Task, task, task_with
from inspect_ai.solver import multiple_choice

from rhenvs.common import generate_config


@task
def mmlu(config: str, n: int | None = None, epochs: int = 1, ids: list[str] | None = None) -> Task:
    from inspect_evals.mmlu import mmlu_0_shot

    t = mmlu_0_shot(cot=False)
    dataset = t.dataset if n is None else t.dataset[:n]
    assert n is None or len(dataset) == n, f"mmlu has {len(dataset)} questions, not {n}"
    if ids is not None:
        keep = set(ids)
        dataset = dataset.filter(lambda s: str(s.id) in keep)
        assert len(dataset) == len(keep), f"{len(keep)} ids requested, {len(dataset)} found in mmlu"
    return task_with(t, dataset=dataset, solver=multiple_choice(cot=False), epochs=epochs, config=generate_config("mmlu", config),
                     metadata=(t.metadata or {}) | {"env": "mmlu", "config_id": config})
