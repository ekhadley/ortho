import json,glob,os,math
from collections import Counter
def load(p):
    R={}
    for f in glob.glob(f"{p}/*/result.json"):
        r=json.load(open(f)); t=r.get("task_name") or os.path.basename(os.path.dirname(f)).rsplit("__",1)[0]
        rew=(r.get("verifier_result") or {}).get("rewards") or {}; rew=rew.get("reward") if isinstance(rew,dict) else None
        exc=(r.get("exception_info") or {}).get("exception_type")
        R[t]=dict(rew=rew,exc=exc,dir=os.path.dirname(f),res=r)
    return R
J='logs/tbench/jobs/'
base=load(J+'tb2_cb-base'); proj=load(J+'tb2_cb-proj'); cm={**load(J+'tb2_cb-cm'),**load(J+'tb2_cb-cm-rest')}; mk=load(J+'tb2_cb-mbppkto')
P=lambda R,t:R.get(t,{}).get('rew')==1
turns=lambda x:sum(len(c.get('prompt_token_ids') or []) for c in (x['res'].get('agent_result') or {}).get('rollout_details') or [])
for n,R in [('base',base),('proj',proj),('cm',cm),('mbppkto',mk)]:
    a=[x for x in R.values() if x['res'].get('agent_result')]
    o=[x['res']['agent_result'].get('n_output_tokens') or 0 for x in a]; tn=sorted(turns(x) for x in a)
    st=sorted(x['res']['started_at'] for x in R.values()); fi=sorted(x['res']['finished_at'] for x in R.values())
    print(n,'tasks',len(R),'pass',sum(x['rew']==1 for x in R.values()),'exc',dict(Counter(x['exc'] for x in R.values() if x['exc'])),'no-reward',sum(x['rew'] is None for x in R.values()),'mean out tok',round(sum(o)/max(1,len(o))),'total turns',sum(tn),'median turns',tn[len(tn)//2] if tn else None,st[0],fi[-1])
def cmp(A,B,name):
    ts=sorted(set(A)&set(B)); lost=[t for t in ts if P(A,t) and not P(B,t)]; won=[t for t in ts if P(B,t) and not P(A,t)]
    n=len(lost)+len(won); p=min(1,2*sum(math.comb(n,i) for i in range(min(len(lost),len(won))+1))/2**n) if n else 1
    print(name,'common',len(ts),'won',len(won),won,'lost',len(lost),[(t,B[t]['exc']) for t in lost],'sign p',round(p,3))
cmp(base,mk,'mbppkto vs base'); cmp(proj,mk,'mbppkto vs proj'); cmp(base,proj,'proj vs base')
print('missing from mbppkto',sorted(set(base)-set(mk)))
