"""Is a served prompt_dirs.py row the hook its file describes: next-token log-probs after acts/prompt_dirs/check_prompts.json's token sequences, HF under the same hook against the server.
    .venv/bin/python scripts/pdom_check.py hf <hooks dir> <out json>    box, vLLM stopped: the base model and every hook file of the dir (scripts/vllm_proj.py's math as forward hooks on the
                                                                        decoder layers), the top TOP next tokens and their log-probs per sequence
    .venv/bin/python scripts/pdom_check.py served <row> <hf json>       box, the row served: the same sequences through /v1/completions, and one line: the mean absolute log-prob difference
                                                                        from HF under the row's hook and from the HF base model, over the hooked HF's top COMPARE tokens"""
import json
import sys
from pathlib import Path

import httpx
import torch as t
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText

MODEL_ID, REVISION = "Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
PROMPTS = json.load(open("acts/prompt_dirs/check_prompts.json"))
TOP = 20
COMPARE = 5
STAGE = sys.argv[1]

if STAGE == "hf":
    hooks_dir, out = Path(sys.argv[2]), Path(sys.argv[3])
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, revision=REVISION, dtype=t.bfloat16, device_map="cuda")
    layers = model.model.language_model.layers
    assert len(layers) == 64
    state = {}   # the hook file in force, empty for the base model

    def hook(i: int):
        def f(module, args, output):
            if not state or i not in state["layers"]: return None
            h = output[0] if isinstance(output, tuple) else output
            k = state["layers"].index(i)
            if "u" in state:
                u = state["u"][k]
                s = h.float() @ u - state["c"][i]
                h = h - (s[..., None] * u).to(h.dtype)
            if "add" in state: h = h + state["add"][k].to(h.dtype)
            return (h, *output[1:]) if isinstance(output, tuple) else h
        return f
    for i, layer in enumerate(layers): layer.register_forward_hook(hook(i))

    results = {}
    for path in [None] + sorted(hooks_dir.glob("*.safetensors")):
        state.clear()
        if path is not None:
            saved = load_file(path)
            state["layers"] = saved["layers"].tolist()
            if "u" in saved: state |= dict(u=saved["u"].float().cuda(), c=saved["c"].float().cuda())
            if "add" in saved: state["add"] = saved["add"].float().cuda()
            assert "gen_only" not in saved and ("u" not in state or state["u"].ndim == 2), path
        rows = []
        with t.no_grad():
            for p in PROMPTS:
                logp = model(input_ids=t.tensor([p["ids"]], device="cuda")).logits[0, -1].float().log_softmax(-1)
                top = logp.topk(TOP)
                rows.append(dict(ids=top.indices.tolist(), logp=top.values.tolist()))
        results["base" if path is None else path.stem] = rows
        print(f"{'base' if path is None else path.stem}: top token of each sequence {[r['ids'][0] for r in rows]}", flush=True)
    out.write_text(json.dumps(results))

if STAGE == "served":
    row, hf = sys.argv[2], json.load(open(sys.argv[3]))
    assert row in hf, f"no HF pass for {row}"
    to_hook, to_base, missing = [], [], 0
    for p, hooked, base in zip(PROMPTS, hf[row], hf["base"]):
        body = httpx.post("http://localhost:8000/v1/completions", json=dict(model=f"cb_{row}", prompt=p["ids"], max_tokens=1, temperature=0, logprobs=TOP, return_tokens_as_token_ids=True), timeout=300).json()
        served = {int(k.removeprefix("token_id:")): v for k, v in body["choices"][0]["logprobs"]["top_logprobs"][0].items()}
        base_logp = dict(zip(base["ids"], base["logp"]))
        for tok, logp in zip(hooked["ids"][:COMPARE], hooked["logp"][:COMPARE]):
            if tok not in served: missing += 1; continue
            to_hook.append(abs(served[tok] - logp))
            if tok in base_logp: to_base.append(abs(served[tok] - base_logp[tok]))
    print(f"CHECK {row}: mean |served - HF hooked| {sum(to_hook) / len(to_hook):.3f} over {len(to_hook)} tokens, mean |served - HF base| {sum(to_base) / max(len(to_base), 1):.3f} over {len(to_base)}, {missing} of the hooked HF's top tokens not in the served top {TOP}")
