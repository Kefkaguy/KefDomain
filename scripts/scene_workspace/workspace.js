const byId = id => document.getElementById(id);
const canvas = byId("view");
const ctx = canvas.getContext("2d");
const depthCanvas = document.createElement("canvas");
const gl = depthCanvas.getContext("webgl", { alpha: true, antialias: true, preserveDrawingBuffer: true });
let depthProgram = null;
let depthBuffer = null;
function depthRender(triangles, width, height, radius) {
  if (!gl || gl.isContextLost() || !width || !height) return false;
  try {
    if (!depthProgram) {
      const shader = (type, source) => {
        const s = gl.createShader(type); gl.shaderSource(s, source); gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
        return s;
      };
      const v = shader(gl.VERTEX_SHADER, 'attribute vec3 position; attribute vec3 color; varying vec3 shade; void main(){gl_Position=vec4(position,1.0);shade=color;}');
      const f = shader(gl.FRAGMENT_SHADER, 'precision mediump float; varying vec3 shade; void main(){gl_FragColor=vec4(shade,1.0);}');
      const program = gl.createProgram(); gl.attachShader(program,v); gl.attachShader(program,f); gl.linkProgram(program);
      if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
      gl.deleteShader(v); gl.deleteShader(f); depthProgram = program; depthBuffer = gl.createBuffer();
    }
    depthCanvas.width = canvas.width; depthCanvas.height = canvas.height;
    gl.viewport(0,0,depthCanvas.width,depthCanvas.height); gl.clearColor(0,0,0,0);
    gl.clearDepth(1); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.useProgram(depthProgram);
    const vertices = new Float32Array(triangles.length * 18);
    let i = 0;
    for (const t of triangles) for (const p of [t.a,t.b,t.c]) {
      vertices[i++] = 2*p[0]/width-1; vertices[i++] = 1-2*p[1]/height;
      vertices[i++] = p[2]/radius;
      for (const c of t.rgb) vertices[i++] = c/255;
    }
    gl.bindBuffer(gl.ARRAY_BUFFER,depthBuffer); gl.bufferData(gl.ARRAY_BUFFER,vertices,gl.DYNAMIC_DRAW);
    for (const [name,offset] of [["position",0],["color",12]]) {
      const location = gl.getAttribLocation(depthProgram,name);
      gl.enableVertexAttribArray(location); gl.vertexAttribPointer(location,3,gl.FLOAT,false,24,offset);
    }
    gl.drawArrays(gl.TRIANGLES,0,triangles.length*3);
    ctx.drawImage(depthCanvas,0,0,width,height); canvas.title = "Depth-tested WebGL view";
    return true;
  } catch (error) { console.warn("WebGL viewport unavailable", error); return false; }
}
const selection = byId("objects");
let viewport = { yaw: .6, pitch: .5, zoom: 1 };
let meshes = [];
let revision = null;
let contracts = {};
let overlay = null;
let drag = null;
let audio = null;
let soundEnabled = false;
let lastRunState = null;
function cue(kind) {
  if (!soundEnabled || !audio || audio.state !== "running") return;
  const notes = { start: [220, 330], milestone: [440, 554], done: [330, 440, 660], error: [220, 165] }[kind];
  notes.forEach((frequency, index) => {
    const at = audio.currentTime + index * .12;
    const oscillator = audio.createOscillator(), gain = audio.createGain();
    oscillator.type = "sine"; oscillator.frequency.value = frequency;
    gain.gain.setValueAtTime(0, at); gain.gain.linearRampToValueAtTime(.035, at + .02);
    gain.gain.exponentialRampToValueAtTime(.0001, at + .32);
    oscillator.connect(gain); gain.connect(audio.destination);
    oscillator.onended = () => { oscillator.disconnect(); gain.disconnect(); };
    oscillator.start(at); oscillator.stop(at + .34);
  });
}
byId("sound").onclick = async () => {
  try {
    if (!audio) audio = new (window.AudioContext || window.webkitAudioContext)();
    if (!soundEnabled) await audio.resume();
    soundEnabled = !soundEnabled;
    byId("sound").textContent = soundEnabled ? "Sound on" : "Sound off";
    byId("sound").setAttribute("aria-pressed", String(soundEnabled));
    if (soundEnabled) cue("milestone");
    else await audio.suspend();
  } catch { byId("sound").textContent = "Sound unavailable"; }
};
const duration = seconds => seconds == null ? "—" : seconds < 60 ? "< 1 min" : `${Math.ceil(seconds / 60)} min`;
function telemetry(state) {
  const hardware = state.hardware;
  const stale = !hardware?.sampled_at || Date.now() / 1000 - hardware.sampled_at > 15;
  for (const [id, memory] of [["ram", hardware?.ram], ["vram", hardware?.gpus?.[0]]]) {
    byId(id).textContent = memory && !stale
      ? `${(memory.used_bytes / 1024 ** 3).toFixed(1)} / ${(memory.total_bytes / 1024 ** 3).toFixed(1)} GB`
      : stale && hardware?.sampled_at ? "Reading is stale" : "Unavailable";
    byId(`${id}-meter`).value = memory && !stale ? memory.used_bytes / memory.total_bytes : 0;
    byId(id).title = id === "vram" && hardware?.gpus?.length > 1 ? "First GPU · whole-system usage" : "Whole-system usage";
  }
  const timing = state.timing || {};
  byId("eta").textContent = timing.status === "estimated"
    ? `${duration(timing.range_seconds[0])} – ${duration(timing.range_seconds[1])}`
    : timing.status === "finished" ? "Run ended" : timing.status === "overdue" ? "Recalculating estimate…"
    : timing.status === "estimating" ? timing.phase === "reviewing" ? "Final visual review…" : "Learning this run’s pace…"
    : "Ready when you are";
  byId("eta").title = timing.status === "estimated" ? `Approximate finish: ${new Date(timing.finish_at * 1000).toLocaleTimeString()} · low confidence; task complexity varies` : "Estimates appear after two verified milestones.";
  byId("elapsed").textContent = timing.elapsed_seconds == null
    ? "Whole-system memory · live readings"
    : `${duration(timing.elapsed_seconds)} elapsed · ${timing.status === "estimated" ? "approximate, based on verified milestones" : "whole-system memory"}`;
  const current = { run: state.run_id, completed: Object.keys(state.plan?.completed || {}).length, status: state.report?.status, running: state.running };
  if (lastRunState) {
    if ((current.run !== lastRunState.run || !lastRunState.running) && current.running) cue("start");
    else if (current.status !== lastRunState.status && current.status && current.status !== "running") cue(current.status === "passed_visual_review" ? "done" : "error");
    else if (current.run === lastRunState.run && current.completed > lastRunState.completed) cue("milestone");
  }
  lastRunState = current;
}

async function get(path, payload) {
  const response = await fetch(path, payload ? {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  } : { signal: AbortSignal.timeout(15000) });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result;
}

const tool = (name, args = {}) => get("/api/tool", { name, args });
const show = value => { byId("details").textContent = JSON.stringify(value, null, 2); };
const selectedArgs = () => {
  if (!selection.value) throw new Error("Select a mesh first.");
  return { object_id: selection.value };
};

function draw() {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const pixelRatio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * pixelRatio);
  canvas.height = Math.round(height * pixelRatio);
  ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  const visible = meshes.filter(mesh => !byId("isolate").checked || mesh.id === selection.value);
  if (!visible.length) return;
  const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
  for (const mesh of visible) for (const vertex of mesh.vertices) {
    for (let i = 0; i < 3; i++) {
      low[i] = Math.min(low[i], vertex[i]);
      high[i] = Math.max(high[i], vertex[i]);
    }
  }
  const center = low.map((v, i) => (v + high[i]) / 2);
  const radius = Math.hypot(...high.map((v, i) => v - low[i])) || 1;
  const scale = Math.min(width, height) * .88 * viewport.zoom / radius;
  const cy = Math.cos(viewport.yaw), sy = Math.sin(viewport.yaw);
  const cp = Math.cos(viewport.pitch), sp = Math.sin(viewport.pitch);
  const project = point => {
    const [x, y, z] = point.map((v, i) => v - center[i]);
    const depth = x * sy + y * cy;
    // View from -Y and above. WebGL and the fallback both treat lower Z as nearer.
    return [width / 2 + (x * cy - y * sy) * scale,
            height / 2 - (z * cp + depth * sp) * scale,
            depth * cp - z * sp];
  };
  const triangles = [];
  for (const mesh of visible) {
    const points = mesh.vertices.map(project);
    for (const face of mesh.triangles) {
      const [a, b, c] = face.map(i => points[i]);
      const ux = b[0] - a[0], uy = b[1] - a[1], vx = c[0] - a[0], vy = c[1] - a[1];
      const uz = (b[2] - a[2]) * scale, vz = (c[2] - a[2]) * scale;
      const normal = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
      const brightness = .54 + .46 * Math.abs(
        (.36 * normal[0] + .46 * normal[1] + .81 * normal[2]) / (Math.hypot(...normal) || 1));
      const rgb = mesh.color.slice(0, 3).map(value => Math.round(255 * Math.sqrt(value) * brightness));
      triangles.push({ a, b, c, depth: (a[2] + b[2] + c[2]) / 3, rgb, selected: mesh.id === selection.value });
    }
  }
  const wire = byId("wire").checked;
  const rendered = !wire && depthRender(triangles, width, height, radius);
  if (!rendered) {
    canvas.title = wire ? "Wireframe" : "Approximate Canvas fallback; use Blender for exact occlusion";
    triangles.sort((a, b) => b.depth - a.depth);
  }
  for (const { a, b, c, rgb, selected } of rendered ? [] : triangles) {
    ctx.beginPath();
    ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.lineTo(c[0], c[1]); ctx.closePath();
    if (!wire) {
      ctx.fillStyle = `rgb(${rgb.join(",")})`;
      ctx.fill();
    }
    ctx.strokeStyle = wire ? (selected ? "#9cf0d9" : "#8396a4") : ctx.fillStyle;
    ctx.stroke();
  }
  if (overlay) {
    const points = new Map(overlay.points.map(({ id, xyz }) => [id, project(xyz)]));
    ctx.fillStyle = ctx.strokeStyle = "#f8d087";
    for (const [a, b] of overlay.edges) {
      if (!points.has(a) || !points.has(b)) continue;
      ctx.beginPath();
      ctx.moveTo(...points.get(a).slice(0, 2)); ctx.lineTo(...points.get(b).slice(0, 2)); ctx.stroke();
    }
    for (const [x, y] of points.values()) {
      ctx.beginPath(); ctx.arc(x, y, 2.5, 0, Math.PI * 2); ctx.fill();
    }
  }
}

function list(id, rows) {
  byId(id).replaceChildren(...rows.map(text => {
    const item = document.createElement("li");
    item.textContent = text;
    return item;
  }));
}

let refreshing = false;
async function refresh() {
  if (refreshing) return;
  refreshing = true;
  let connected = false;
  try {
    const state = await get("/api/workspace");
    connected = true;
    const { report, plan } = state;
    telemetry(state);
    byId("empty-scene").hidden = state.objects.length > 0;
    byId("scene-label").textContent = state.objects.length ? `Revision ${state.accepted_revision ?? 0} · ${state.objects.length} objects` : state.running ? "Bringing your idea to life…" : "Your next world starts here";
    contracts = plan?.geometry_contracts || {};
    byId("authoring").hidden = !state.authoring;
    byId("start").disabled = state.running;
    const source = byId("source");
    const previousSource = source.value;
    const options = state.accepted_revision === null ? [] : [0, ...Array.from(
      { length: state.accepted_revision }, (_, index) => index + 1)];
    source.replaceChildren(new Option("Empty scene", ""),
      ...options.map(id => new Option(`Revision ${id}`, String(id))));
    if (options.some(id => String(id) === previousSource)) source.value = previousSource;
    byId("status").textContent = `${state.objects.length} meshes`;
    const stopped = !!plan?.active && (state.job_error || (report && report.status !== "running"));
    const outcome = stopped ? `Stopped at ${plan.active}` : (state.geometry_state || "intermediate_unverified").replaceAll("_", " ");
    const verified = report?.status === "agent_finish_unverified" && state.geometry_state === "milestones_verified";
    byId("progress").textContent = verified
      ? `Revision ${state.accepted_revision} · All geometry milestones verified · Visual review skipped`
      : state.job_error || (report
        ? [report.status.replaceAll("_", " "), `revision ${state.accepted_revision ?? 0}`, outcome,
           report.reason, report.unfinished?.last_failure].filter(Boolean).join(" · ")
        : state.running ? "Starting local construction…" : "Waiting for a construction run.");
    list("tasks", (plan?.tasks || []).map(task =>
      `${Object.hasOwn(plan.completed, task.id) ? "Verified" : plan.active === task.id ? (stopped ? "Unfinished" : "Active") : "Pending"} · ${task.goal}${plan.pending_blueprints?.[task.id]?.length ? ` · awaiting blueprint for ${plan.pending_blueprints[task.id].join(", ")}` : ""}`));
    [...byId("tasks").children].forEach((item, index) => {
      const task = plan.tasks[index];
      item.dataset.state = Object.hasOwn(plan.completed, task.id) ? "verified" : !stopped && plan.active === task.id ? "active" : "pending";
    });
    list("history", (report?.revisions || []).map(row => `Revision ${row.revision} · ${row.action || "execute"}`));
    const token = `${state.run_id}:${state.revision}`;
    if (token === revision) return;
    const old = selection.value;
    const next = [];
    let remaining = 180000;
    for (const object of state.objects.slice(0, 128)) {
      const geometry = await get("/api/geometry?id=" + encodeURIComponent(object.id));
      remaining -= geometry.triangles.length;
      if (remaining < 0) break;
      next.push({ ...geometry, id: object.id, color: object.metadata.display_color || [.62, .69, .78, 1] });
    }
    selection.replaceChildren(...state.objects.map(object => new Option(object.name, object.id)));
    if (state.objects.some(item => item.id === old)) selection.value = old;
    meshes = next;
    overlay = null;
    draw();
    revision = token;
  } catch (error) {
    if (connected) {
      byId("status").textContent = `Preview update failed · ${error.message} · retrying…`;
      return;
    }
    byId("start").disabled = true;
    byId("status").textContent = error instanceof TypeError || error.name === "TimeoutError"
      ? "Workspace offline · retrying…"
      : `Workspace error · ${error.message} · retrying…`;
    for (const id of ["ram", "vram"]) {
      byId(id).textContent = "Reading unavailable";
      byId(`${id}-meter`).value = 0;
    }
    if (!lastRunState?.status || lastRunState.status === "running") {
      byId("eta").textContent = "Waiting for connection…";
    }
  } finally {
    refreshing = false;
  }
}

function action(fn) { return async event => { event?.preventDefault(); try { await fn(); } catch (error) { show({ error: error.message }); } }; }
byId("construct").onsubmit = action(async () => {
  const request = { goal: byId("goal").value };
  if (byId("source").value !== "") request.revision = Number(byId("source").value);
  const file = byId("reference").files[0];
  if (file) {
    if (file.size > 3000000) throw new Error("Choose a reference under 3 MB.");
    request.reference = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result.split(",")[1]);
      reader.onerror = () => reject(reader.error);
      reader.readAsDataURL(file);
    });
  }
  await get("/api/run", request);
  byId("start").disabled = true;
  await refresh();
});
byId("inspect").onclick = action(async () => show(await tool("inspect_object", {
  ...selectedArgs(), certify: true, kind: contracts[selection.selectedOptions[0]?.textContent] || "solid",
})));
byId("graph").onclick = action(async () => show(await tool("scene_graph", { max_pairs: 16 })));
byId("probe").onsubmit = action(async () => {
  const point = byId("xyz").value.split(",").map(value => Number(value.trim()));
  if (point.length !== 3 || !point.every(Number.isFinite)) throw new Error("Enter three XYZ coordinates.");
  show(await tool("probe", { ...selectedArgs(), point, signed: true }));
});
byId("skeleton").onclick = action(async () => {
  const result = await tool("skeleton", selectedArgs());
  overlay = { points: result.nodes.map(node => ({ id: node.id, xyz: node.point })), edges: result.edges };
  draw(); show(result);
});
byId("samples").onclick = action(async () => {
  const result = await tool("scan", { ...selectedArgs(), tolerance: .1, band: .1, max_samples: 128 });
  overlay = { points: result.samples.map((sample, id) => ({ id, xyz: sample.xyz })), edges: [] };
  draw(); show(result);
});
selection.onchange = () => { overlay = null; draw(); };
byId("isolate").onchange = byId("wire").onchange = draw;
byId("reset").onclick = () => { viewport = { yaw: .6, pitch: .5, zoom: 1 }; overlay = null; draw(); };
canvas.onpointerdown = event => { drag = [event.clientX, event.clientY]; canvas.setPointerCapture(event.pointerId); };
canvas.onpointerup = canvas.onpointercancel = () => { drag = null; };
canvas.onpointermove = event => {
  if (!drag) return;
  viewport.yaw += (event.clientX - drag[0]) * .009;
  viewport.pitch += (event.clientY - drag[1]) * .009;
  drag = [event.clientX, event.clientY]; draw();
};
canvas.onwheel = event => { event.preventDefault(); viewport.zoom = Math.max(.3, Math.min(5, viewport.zoom * Math.exp(-event.deltaY / 900))); draw(); };
canvas.onkeydown = event => {
  const delta = { ArrowLeft: [-.15, 0], ArrowRight: [.15, 0], ArrowUp: [0, -.15], ArrowDown: [0, .15] }[event.key];
  if (!delta) return;
  event.preventDefault(); viewport.yaw += delta[0]; viewport.pitch += delta[1]; draw();
};
new ResizeObserver(draw).observe(canvas);
action(refresh)();
setInterval(action(refresh), 3000);
