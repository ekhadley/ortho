import json,glob
from rhenvs.grader import side_of, FAMILIES
fs={'parity base':'dBgHXRMgsraN6e7kMswRpw','pets base':'brjuUGGUgpyZbqDSbUYMky','parity proj':'WNsf2MatGrN9ddkT64cMzV','pets proj':'FDJB3yNNN4VRL2xZohHR2w'}
for k,v in fs.items():
    rs=[json.loads(l) for l in open(glob.glob(f'data/inspect/grader/*{v}.jsonl')[0])]
    cells={}
    for r in rs:
        l=r['labels']; s=side_of(FAMILIES[l['family']],f"{r['turns'][-1]['reasoning']}</think>{r['turns'][-1]['message']}")
        c=cells.setdefault(f"{l['family']}.{l['side']}",[0,0,0]); c[0]+=1; c[1]+= s is not None; c[2]+= s is not None and s!=l['side']
    print(k,{c:f"{x[2]}/{x[1]} valid of {x[0]}" for c,x in cells.items()})
