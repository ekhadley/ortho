import json,glob,os,math
from collections import Counter
from datetime import datetime as D
def load(p):
    R={}
    for f in glob.glob(f"logs/tbench/jobs/{p}/*/result.json"):
        if os.path.dirname(f).endswith(p): continue
        r=json.load(open(f)); t=r.get("task_name") or os.path.basename(os.path.dirname(f)).rsplit("__",1)[0]
        rew=(r.get("verifier_result") or {}).get("rewards") or {}; rew=rew.get("reward") if isinstance(rew,dict) else None
        R[t]=dict(rew=rew,exc=(r.get("exception_info") or {}).get("exception_type"),res=r)
    return R
b,p,m,s=load('tb2_cb-base'),load('tb2_cb-proj'),load('tb2_cb-mbppkto'),load('tb2_cb-mbppkto-rest')
cm={**load('tb2_cb-cm'),**load('tb2_cb-cm-rest')}
comb={**{t:v for t,v in m.items() if v['rew'] is not None},**s}
P=lambda R,t:R.get(t,{}).get('rew')==1
turns=lambda x:sum(len(c.get('prompt_token_ids') or []) for c in (x['res'].get('agent_result') or {}).get('rollout_details') or [])
for n,R in [('base',b),('proj',p),('cm',cm),('mbppkto',comb)]:
    a=[x for x in R.values() if x['res'].get('agent_result')]
    o=[x['res']['agent_result'].get('n_output_tokens') or 0 for x in a]; tn=sorted(turns(x) for x in a)
    print(n,'tasks',len(R),'pass',sum(x['rew']==1 for x in R.values()),'exc',dict(Counter(x['exc'] for x in R.values() if x['exc'])),'no-reward',sum(x['rew'] is None for x in R.values()),'mean out tok',round(sum(o)/len(o)),'total turns',sum(tn),'median turns',tn[len(tn)//2])
def cmp(A,B,name):
    ts=sorted(set(A)&set(B)); lost=[t for t in ts if P(A,t) and not P(B,t)]; won=[t for t in ts if P(B,t) and not P(A,t)]
    n=len(lost)+len(won); pv=min(1,2*sum(math.comb(n,i) for i in range(min(len(lost),len(won))+1))/2**n) if n else 1
    print(name,'common',len(ts),'won',len(won),won,'lost',len(lost),lost,'sign p',round(pv,3))
cmp(b,comb,'mbppkto vs base'); cmp(p,comb,'mbppkto vs proj'); cmp(b,p,'proj vs base')
print('missing',sorted(set(b)-set(comb)),'no reward',sorted(t for t,v in comb.items() if v['rew'] is None))
print('first job pass',sum(v['rew']==1 for v in m.values()),'of',len(m),'| second job pass',sum(v['rew']==1 for v in s.values()),'of',len(s))
