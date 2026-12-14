import json
d=json.load(open('/home/ek/.claude/projects/-home-ek-wgmn-ortho/45de38ab-c507-4b4b-9033-606139f2efc0/tool-results/mcp-claude_ai_Google_Docs-read_doc-1793852101893.txt'))
c=d['content'] if 'content' in d else d
def text(t):
    out=[]
    for e in t['documentTab']['body']['content']:
        for x in e.get('paragraph',{}).get('elements',[]):
            out.append(x.get('textRun',{}).get('content',''))
    return ''.join(out)
def walk(tabs,dep=0):
    for t in tabs:
        p=t['tabProperties']; s=text(t)
        print(' '*dep,p['tabId'],p['title'],len(s))
        walk(t.get('childTabs',[]),dep+2)
walk(c['tabs'])
for t in c['tabs']:
    if t['tabProperties']['title'] in('Overview','Tasklist','Experiments'):
        print('=====',t['tabProperties']['title']); print(text(t)[:3500])
    for ch in t.get('childTabs',[])[-2:]:
        print('=====',ch['tabProperties']['title']); print(text(ch)[:2500])
