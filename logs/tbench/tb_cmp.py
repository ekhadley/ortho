import json,glob,os
from collections import Counter
def load(paths):
    R={}
    for p in paths:
        for f in glob.glob(f"{p}/*/result.json"):
            r=json.load(open(f)); t=r.get("task_name") or os.path.basename(os.path.dirname(f)).rsplit("__",1)[0]
            rew=(r.get("verifier_result") or {}).get("rewards") or {}; rew=rew.get("reward") if isinstance(rew,dict) else None
            exc=(r.get("exception_info") or {}).get("exception_type")
            R[t]=dict(rew=rew,exc=exc,dir=os.path.dirname(f),res=r)
    return R
J='/tmp/cm/tbench/jobs/'
base=load([J+'tb2_cb-base']); cm=load([J+'tb2_cb-cm',J+'tb2_cb-cm-rest']); proj=load(['logs/tbench/jobs/tb2_cb-proj'])
for n,R in [('base',base),('cm',cm),('proj',proj)]:
    print(n,len(R),'pass',sum(x['rew']==1 for x in R.values()),'exc',Counter(x['exc'] for x in R.values() if x['exc']),'no-reward',sum(x['rew'] is None for x in R.values()))
P=lambda R,t:R.get(t,{}).get('rew')==1
ts=sorted(set(base)&set(proj))
lost=[t for t in ts if P(base,t) and not P(proj,t)]; won=[t for t in ts if P(proj,t) and not P(base,t)]
print('lost',len(lost),[(t,proj[t]['exc']) for t in lost]); print('won',len(won),won)
print('common',len(ts),'missing',set(base)-set(proj))
lc=[t for t in ts if P(base,t) and not P(cm,t)]; wc=[t for t in ts if P(cm,t) and not P(base,t)]; print('cm lost',len(lc),'won',len(wc))
print('proj vs cm both-lost',len(set(lost)&set(lc)))
if ts: print(list(proj[ts[0]]['res'].keys()))
print('---')
def turns(x):
    d=x['res']['agent_result'].get('rollout_details') or []
    return sum(len(c.get('prompt_token_ids') or []) for c in d)
for n,R in [('base',base),('cm',cm),('proj',proj)]:
    o=[x['res']['agent_result'].get('n_output_tokens') or 0 for x in R.values() if x['res'].get('agent_result')]
    tn=[turns(x) for x in R.values() if x['res'].get('agent_result')]
    st=sorted(x['res']['started_at'] for x in R.values()); fi=sorted(x['res']['finished_at'] for x in R.values())
    print(n,'mean out tok',round(sum(o)/len(o)),'total turns',sum(tn),'median turns',sorted(tn)[len(tn)//2],st[0],fi[-1])
for t in sorted(set(lost+won)): print(t,'base',base[t]['rew'],base[t]['exc'],turns(base[t]),'proj',proj[t]['rew'],proj[t]['exc'],turns(proj[t]))
print('timeouts both',sum(1 for t in ts if base[t]['exc'] and proj[t]['exc']),'base only',[t for t in ts if base[t]['exc'] and not proj[t]['exc']],'proj only',[t for t in ts if proj[t]['exc'] and not base[t]['exc']])
print('won also by cm',[t for t in won if P(cm,t)])
tl=[t for t in ts if not proj[t]['exc'] and not base[t]['exc']]; print('non-timeout both n',len(tl),'turns base/proj',sum(turns(base[t]) for t in tl),sum(turns(proj[t]) for t in tl))
