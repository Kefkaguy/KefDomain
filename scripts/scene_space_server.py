"""Local-only spatial inspection HTTP API and offline interactive wireframe viewer."""
import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.scene_tools import SpatialTools  # noqa: E402
from src.scene_world import SceneWorld  # noqa: E402

PAGE = '''<!doctype html><html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>KefDomain Scene Space</title>
<style>body{background:#111827;color:#e5e7eb;font:15px system-ui;margin:24px}main{display:grid;grid-template-columns:minmax(240px,1fr) 2fr;gap:20px}canvas{width:100%;height:65vh;background:#0b1220;border:1px solid #475569;touch-action:none}button,input,select{padding:8px;margin:4px}pre{white-space:pre-wrap;overflow-wrap:anywhere}img{max-width:100%;max-height:180px}@media(max-width:700px){main{display:block}}</style>
<h1>KefDomain · Scene Space</h1><main><section><button id="refresh">Refresh</button><select id="objects"></select><h3>Spatial probe (world XYZ)</h3><input id="point" value="0,0,0"><button id="probe">Probe</button><button id="signed">Signed field</button><button id="topology">Topology</button><button id="fit">Shape fit</button><button id="sections">Sections</button><button id="skeleton">Skeleton</button><button id="knowledge">Knowledge</button><button id="deps">Dependencies</button><button id="graph">Scene graph</button><button id="sleep">Sleep object</button><pre id="info"></pre><h3>Reference (local preview)</h3><input type="file" id="ref" accept="image/*"><img id="preview" alt=""></section><section><canvas id="view"></canvas><p>Drag to orbit · wireframe preview · reference is not used for construction here.</p></section></main>
<script>
const $=id=>document.getElementById(id), canvas=$('view'),ctx=canvas.getContext('2d');let mesh=null,ax=.45,ay=.6,last=null;
async function api(name,args={}){const r=await fetch('/api/tool',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name,args})});const j=await r.json();if(!r.ok)throw Error(j.error);return j;}
function show(v){$('info').textContent=JSON.stringify(v,null,2)}
function draw(){let w=canvas.clientWidth,h=canvas.clientHeight;canvas.width=w;canvas.height=h;ctx.clearRect(0,0,w,h);if(!mesh||!mesh.vertices.length)return;let lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];for(const p of mesh.vertices)for(let i=0;i<3;i++){lo[i]=Math.min(lo[i],p[i]);hi[i]=Math.max(hi[i],p[i])}let c=lo.map((v,i)=>(v+hi[i])/2),s=Math.min(w,h)*.7/Math.max(...hi.map((v,i)=>v-lo[i]),1e-9);let projected=mesh.vertices.map(p=>{let [x,y,z]=p.map((v,i)=>v-c[i]);let a=x*Math.cos(ay)+z*Math.sin(ay),b=-x*Math.sin(ay)+z*Math.cos(ay);return [w/2+a*s,h/2-(y*Math.cos(ax)-b*Math.sin(ax))*s]});ctx.strokeStyle='#60a5fa';ctx.globalAlpha=.65;ctx.beginPath();for(const t of mesh.triangles){let p=projected[t[0]];ctx.moveTo(...p);ctx.lineTo(...projected[t[1]]);ctx.lineTo(...projected[t[2]]);ctx.lineTo(...p)}ctx.stroke();ctx.globalAlpha=1}
async function select(){let id=$('objects').value;if(!id){mesh=null;draw();return}const r=await fetch('/api/geometry?id='+encodeURIComponent(id));if(!r.ok)throw Error('Geometry unavailable');mesh=await r.json();show(await api('inspect_object',{object_id:id}));draw()}
async function refresh(){let old=$('objects').value,items=await api('list_objects');$('objects').replaceChildren(...items.map(o=>{let el=document.createElement('option');el.value=o.id;el.textContent=o.name;return el}));if(items.some(o=>o.id===old))$('objects').value=old;await select()}
function act(fn){return async()=>{try{await fn()}catch(e){show({error:String(e)})}}} $('refresh').onclick=act(refresh);$('objects').onchange=act(select);$('probe').onclick=act(async()=>show(await api('probe',{object_id:$('objects').value,point:$('point').value.split(',').map(Number),signed:true})));$('signed').onclick=act(async()=>show(await api('signed_probe',{object_id:$('objects').value,point:$('point').value.split(',').map(Number)})));$('topology').onclick=act(async()=>show(await api('topology',{object_id:$('objects').value})));$('fit').onclick=act(async()=>show(await api('shape_fit',{object_id:$('objects').value,samples:128})));$('sections').onclick=act(async()=>show(await api('section_graph',{object_id:$('objects').value,slices:12})));$('skeleton').onclick=act(async()=>show(await api('skeleton',{object_id:$('objects').value})));$('knowledge').onclick=act(async()=>show(await api('knowledge',{object_id:$('objects').value,include_stale:true})));$('deps').onclick=act(async()=>show(await api('dependencies',{object_id:$('objects').value})));$('graph').onclick=act(async()=>show(await api('scene_graph',{max_pairs:16})));$('sleep').onclick=act(async()=>show(await api('sleep',{object_id:$('objects').value})));canvas.onpointerdown=e=>{last=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId)};canvas.onpointermove=e=>{if(last){ay+=(e.clientX-last[0])*.01;ax+=(e.clientY-last[1])*.01;last=[e.clientX,e.clientY];draw()}};canvas.onpointerup=canvas.onpointercancel=()=>last=null;window.onresize=draw;let url;$('ref').onchange=()=>{if(url)URL.revokeObjectURL(url);if($('ref').files[0]){$('preview').src=url=URL.createObjectURL($('ref').files[0])}};act(refresh)();
</script></html>'''


def handler(world):
    tools = SpatialTools(world)

    class Handler(BaseHTTPRequestHandler):
        def send(self, value, code=200, html=False):
            data = value.encode() if html else json.dumps(value, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8" if html else "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            from urllib.parse import parse_qs, urlsplit
            parsed = urlsplit(self.path)
            try:
                if parsed.path == "/":
                    self.send(PAGE, html=True)
                elif parsed.path == "/api/geometry":
                    self.send(world.geometry(parse_qs(parsed.query)["id"][0]))
                elif parsed.path == "/api/catalog":
                    self.send(tools.catalog())
                else:
                    self.send({"error": "Not found"}, 404)
            except (ValueError, KeyError, IndexError) as exc:
                self.send({"error": str(exc)}, 400)

        def do_POST(self):
            try:
                if self.path != "/api/tool":
                    self.send({"error": "Not found"}, 404)
                    return
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("JSON required")
                origin = self.headers.get("Origin")
                if origin and origin != f"http://127.0.0.1:{self.server.server_port}":
                    raise ValueError("Unexpected origin")
                size = int(self.headers.get("Content-Length", "0"))
                if not 1 <= size <= 65536:
                    raise ValueError("Invalid request length")
                request = json.loads(self.rfile.read(size))
                self.send(tools.call(request["name"], request.get("args", {})))
            except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                self.send({"error": str(exc)}, 400)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with SceneWorld(args.database) as world:
        with HTTPServer(("127.0.0.1", args.port), handler(world)) as server:
            print(f"http://127.0.0.1:{server.server_port}", flush=True)
            server.serve_forever()


if __name__ == "__main__":
    main()
