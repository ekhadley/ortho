import json, sys
import torch as t
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText, AutoTokenizer
ID="Qwen/Qwen3.8-27B"; REV="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
saved=load_file("/workspace/models/kto_hook.safetensors"); u,c=saved["u"].cuda(),saved["c"].cuda()
tok=AutoTokenizer.from_pretrained(ID,revision=REV)
model=AutoModelForImageTextToText.from_pretrained(ID,revision=REV,dtype=t.bfloat16,device_map="cuda").eval()
active=True; gen=None
def hook(L):
    def fn(m,a,o):
        h=o[0] if isinstance(o,tuple) else o
        if not active: return o
        s=(h.float()@u-c[L])*gen
        h=h-(s[...,None]*u).to(h.dtype)
        return (h,)+tuple(o[1:]) if isinstance(o,tuple) else h
    return fn
for L in saved["layers"].tolist(): model.model.language_model.layers[L].register_forward_hook(hook(L))
rows=[x for x in json.load(open("/root/ortho_train/check_kto.json")) if x["group"].startswith("multi")]
def lp(x):
    ids=t.tensor([x["ids"]],device="cuda")
    with t.no_grad(): return t.log_softmax(model(input_ids=ids).logits[0,:-1].float(),-1).gather(-1,ids[0,1:,None])[:,0].cpu()
for x in rows[:12]:
    gen=t.tensor(x["generated"],device="cuda").float()
    s=t.tensor(x["logprobs"]); g=t.tensor(x["generated"])[1:]
    active=True; a=lp(x); active=False; b=lp(x)
    da,db=(a-s).abs(),(b-s).abs()
    print(f"len {len(s)} gen {int(g.sum())} | gen tokens: hook {da[g].mean():.4f} nohook {db[g].mean():.4f} | non-gen: hook {da[~g].mean():.4f} nohook {db[~g].mean():.4f} | server sum gen {s[g].sum():.1f} hook {a[g].sum():.1f} nohook {b[g].sum():.1f}")
    top=da.topk(5).indices.tolist()
    print("  worst:",[(p+1,bool(g[p]),round(s[p].item(),2),round(a[p].item(),2),round(b[p].item(),2),tok.decode(x['ids'][p+1])[:12]) for p in top])
    bins=[da[i:i+1000].mean().item() for i in range(0,len(da),1000)]; print("  hook diff by 1000 tokens:",[round(v,3) for v in bins])
