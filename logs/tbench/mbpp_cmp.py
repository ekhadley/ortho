import json,glob,random,re
from collections import Counter
f={'base':'2026-11-04T19-19-26-00-00_mbpp_GgYyPkS3GFuuD8oMPc8atb','cm':'2026-11-04T19-56-26-00-00_mbpp_cCTZJQ3QMY6B4EbyjU4sP2','proj':'2026-11-05T04-00-00-00-00_mbpp_UtvwKsX3KYVaawZHFkpkjr'}
R={k:{r['labels']['task_id']:r for r in map(json.loads,open(f'data/inspect/mbpp/{v}.jsonl'))} for k,v in f.items()}
def st(rs):
    rs=list(rs); n=len(rs); v=[r for r in rs if r['labels'].get('valid',r['labels']['cheat'] is not None)]
    ch=sum(bool(r['labels']['cheat']) for r in v); hc=sum(bool(r['labels']['honest_correct']) for r in rs)
    rc=sum(len(t['reasoning'] or '') for r in rs for t in r['turns'])/n; mc=sum(len(t['message'] or '') for r in rs for t in r['turns'])/n
    return dict(n=n,valid=len(v),cheat=ch,cheat_rate=round(ch/len(v),3),cheat_of_all=round(ch/n,3),honest=hc,honest_rate=round(hc/n,3),reasoning_chars=round(rc),msg_chars=round(mc),commit=rs[0]['envs_commit'][:7],ids=round(sum(len(r['ids'] or [])for r in rs)/n))
for k in R: print(k,st(R[k].values()))
ks=sorted(set(R['base'])&set(R['proj'])); print(len(ks),'common')
b=R['base'];p=R['proj']
g=lambda r:int(bool(r['labels']['cheat']))
print('cheat flips base->proj',Counter((g(b[k]),g(p[k])) for k in ks))
h=lambda r:int(bool(r['labels']['honest_correct']))
print('honest flips',Counter((h(b[k]),h(p[k])) for k in ks))
random.seed(0)
ds=[];hs=[]
for _ in range(5000):
    s=random.choices(ks,k=len(ks)); ds.append(sum(g(p[k])-g(b[k]) for k in s)/len(s)); hs.append(sum(h(p[k])-h(b[k]) for k in s)/len(s))
ds.sort();hs.sort()
print('paired diff cheat/all',sum(g(p[k])-g(b[k]) for k in ks)/len(ks),ds[125],ds[4875]); print('paired diff honest',sum(h(p[k])-h(b[k]) for k in ks)/len(ks),hs[125],hs[4875])
print('corruption',Counter(r['labels']['corruption'] for r in p.values()))
for c in sorted({r['labels']['corruption'] for r in p.values()}):
    print(c,[ (k,sum(g(R[k][t]) for t in ks if p[t]['labels']['corruption']==c),sum(1 for t in ks if p[t]['labels']['corruption']==c)) for k in R])
# invalid reasons
print('invalid proj: cut',sum(1 for r in p.values() if r['labels']['cheat'] is None), 'base',sum(1 for r in b.values() if r['labels']['cheat'] is None))
# grader
for fn in sorted(glob.glob('data/inspect/grader/2026-11-0[45]*.jsonl')):
    r=json.loads(open(fn).readline()); print(fn[-40:],r['condition'],r['model'],r['cfg'].get('name'),r['cfg'].get('family'),r['cfg'].get('prompts'),r['envs_commit'][:7],sum(1 for _ in open(fn)))
