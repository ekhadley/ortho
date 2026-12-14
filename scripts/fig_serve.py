#!/usr/bin/env python
"""Serves figures/final_figures.html on Tav's tailnet address with its edits kept on Tav: `python scripts/fig_serve.py [port]` from the repo root.
GET / is the page as it is on disk (a rebuild shows on reload), with a script put first in <head> that replaces the page's ff_* localStorage keys with those in
figures/final_figures_edits.json and posts every ff_* key to POST /edits at each change, so every device sees the same edits."""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path("figures/final_figures.html")
EDITS = Path("figures/final_figures_edits.json")
HOST = "100.76.46.122"   # Tav's tailnet address
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8770

SYNC = """<script>
(()=>{const saved=%s;
for(const k of Object.keys(localStorage))if(k.startsWith('ff_'))localStorage.removeItem(k);
for(const [k,v] of Object.entries(saved))localStorage.setItem(k,v);
let q=Promise.resolve();   // posts go one at a time, so the last one to land is the latest state
const push=()=>{const o={};for(const k of Object.keys(localStorage))if(k.startsWith('ff_')&&k!=='ff_t')o[k]=localStorage.getItem(k);const body=JSON.stringify(o);
 q=q.then(()=>fetch('/edits',{method:'POST',keepalive:true,headers:{'Content-Type':'application/json'},body})).then(r=>{if(!r.ok)alert('saving edits failed: '+r.status)})};
const set=Storage.prototype.setItem,rm=Storage.prototype.removeItem;
Storage.prototype.setItem=function(k,v){set.call(this,k,v);if(k.startsWith('ff_'))push()};
Storage.prototype.removeItem=function(k){rm.call(this,k);if(k.startsWith('ff_'))push()};
})();
</script>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/", "/index.html"):
            self.send_error(404)
            return
        edits = EDITS.read_text() if EDITS.exists() else "{}"
        body = PAGE.read_text().replace("<head>", "<head>" + SYNC % edits.replace("</", "<\\/"), 1).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        assert self.path == "/edits", self.path
        edits = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert all(k.startswith("ff_") and isinstance(v, str) for k, v in edits.items())
        EDITS.write_text(json.dumps(edits, indent=1, sort_keys=True))
        self.send_response(204)
        self.end_headers()


print(f"serving {PAGE} at http://{HOST}:{PORT}/, edits in {EDITS}", flush=True)
ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
