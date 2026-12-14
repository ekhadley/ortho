"""On the GPU box: python3 cap_sample.py <row> samples the first Terminal-Bench prompt of each task in ~/cap_prompts.json N times from the served row cb_<row> under the run's request
settings (vm_drive.sh), and keeps the whole response message, so that the calls terminus-2 throws away when they reach max_tokens can be read. Writes ~/cap_sample_<row>.json."""
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROW = sys.argv[1]
N = 8
prompts = json.load(open("/root/cap_prompts.json"))

def sample(job):
    task, i = job
    body = dict(model=f"cb_{ROW}", messages=[dict(role="user", content=prompts[task])], temperature=1.0, max_tokens=8192, top_p=1.0, top_k=-1, chat_template_kwargs=dict(reasoning_effort="low"), seed=i)
    request = urllib.request.Request("http://localhost:8000/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    response = json.load(urllib.request.urlopen(request, timeout=1500))
    return dict(task=task, sample=i, finish_reason=response["choices"][0]["finish_reason"], usage=response["usage"], message=response["choices"][0]["message"])

with ThreadPoolExecutor(12) as pool: out = list(pool.map(sample, [(task, i) for task in prompts for i in range(N)]))
json.dump(out, open(f"/root/cap_sample_{ROW}.json", "w"))
for task in prompts: print(ROW, task, "cut at max_tokens:", sum(o["finish_reason"] == "length" for o in out if o["task"] == task), "of", N, "| completion tokens", sorted(o["usage"]["completion_tokens"] for o in out if o["task"] == task))
