const byId = id => document.getElementById(id);
const canvas = byId("view");
const ctx = canvas.getContext("2d");
const selection = byId("objects");
let viewport = { yaw: .6, pitch: .5, zoom: 1 };
let meshes = [];
let revision = null;
let contracts = {};
let overlay = null;
let drag = null;

async function get(path, payload) {
  const response = await fetch(path, payload && {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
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
    return [width / 2 + (x * cy - y * sy) * scale,
            height / 2 - (z * cp - depth * sp) * scale,
            z * sp + depth * cp];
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
  triangles.sort((a, b) => b.depth - a.depth);
  const wire = byId("wire").checked;
  for (const { a, b, c, rgb, selected } of triangles) {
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
  try {
    const state = await get("/api/workspace");
    const { report, plan } = state;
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
    byId("progress").textContent = state.job_error || (report
      ? `${report.status.replaceAll("_", " ")} · revision ${state.accepted_revision ?? 0} · ${state.geometry_state.replaceAll("_", " ")}`
      : state.running ? "Starting local construction…" : "Waiting for a construction run.");
    list("tasks", (plan?.tasks || []).map(task =>
      `${Object.hasOwn(plan.completed, task.id) ? "Verified" : plan.active === task.id ? "Active" : "Pending"} · ${task.goal}`));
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
    revision = token;
    draw();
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
