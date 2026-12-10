const $ = s => document.querySelector(s);
const NS = "http://www.w3.org/2000/svg";
let state = { pages: [], blocks: [] }, busy = false, bgv = Date.now();
const queue = []; let drawing = false;

function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}

/* ---------- paper ---------- */
function renderPaper() {
  const paper = $("#paper"); paper.innerHTML = "";
  state.pages.forEach((p, i) => {
    const div = document.createElement("div"); div.className = "page"; div.id = "p" + i;
    const svg = el("svg", { viewBox: `0 0 ${p.w} ${p.h}` }, div);
    if (p.kind !== "blank") el("image", { href: `/bg/${i}.png?v=${bgv}`, x: 0, y: 0, width: p.w, height: p.h }, svg);
    if (p.grid) {
      const g = el("g", { stroke: "#ececec", "stroke-width": 0.5 }, svg);
      for (let y = 20; y < p.h; y += 20) el("line", { x1: 0, x2: p.w, y1: y, y2: y }, g);
      for (let x = 20; x < p.w; x += 20) el("line", { y1: 0, y2: p.h, x1: x, x2: x }, g);
    }
    el("g", { class: "ink" }, svg);
    const no = document.createElement("span"); no.className = "no"; no.textContent = i + 1; div.appendChild(no);
    const del = document.createElement("button"); del.className = "del"; del.textContent = "×"; del.title = "delete page";
    del.onclick = () => { if (confirm(`Delete page ${i + 1} and the writing on it?`)) edit("delete_page", { page: i }); };
    div.appendChild(del);
    svg.addEventListener("pointerdown", e => { if (e.target === svg || e.target.tagName === "image") select(null); });
    paper.appendChild(div);
  });
  state.blocks.forEach(b => drawBlock(b, false));
}

async function drawBlock(b, animate) {
  const ink = document.querySelector(`#p${b.page} .ink`); if (!ink) return;
  const g = el("g", { "data-id": b.id }, ink);
  const [x0, y0, x1, y1] = b.bbox;
  el("rect", { class: "hit", x: x0 - 4, y: y0 - 4, width: x1 - x0 + 8, height: y1 - y0 + 8, rx: 2 }, g);
  g.addEventListener("pointerdown", e => startDrag(e, g, b));
  if (b.id === selected) g.classList.add("sel");
  const paths = b.paths.map(([d, w]) => el("path", { d, "stroke-width": Math.max(0.55, w * 1.5) }, g));
  if (!animate) return;
  await reveal(b.page, b.bbox[1], b.bbox[3]);
  setAgent("writing", `writing on p${b.page + 1}`);
  paths.forEach(p => { const L = p.getTotalLength() || 1; p.style.strokeDasharray = L; p.style.strokeDashoffset = L; });
  const pen = tool(b.page, "pen");
  return (async () => {
    for (let i = 0; i < paths.length; i++) {
      const p = paths[i], L = p.getTotalLength() || 1;
      const dur = Math.min(420, Math.max(60, b.paths[i][2] * 0.55));
      await frames(dur, k => {
        const e = k < .5 ? 2 * k * k : 1 - 2 * (1 - k) * (1 - k);
        p.style.strokeDashoffset = L * (1 - e);
        const q = p.getPointAtLength(L * e); place(pen, q.x, q.y);
      });
      p.style.strokeDasharray = "none";
      if (i + 1 < paths.length) {  // pen lifts and travels to the next stroke
        const a = paths[i].getPointAtLength(L), c = paths[i + 1].getPointAtLength(0);
        await frames(25 + Math.min(90, Math.hypot(c.x - a.x, c.y - a.y) * 2), k => place(pen, a.x + (c.x - a.x) * k, a.y + (c.y - a.y) * k - 4 * Math.sin(Math.PI * k)));
      }
    }
    pen.remove();
  })();
}

/* ---------- the agent's hands and eyes on the paper ---------- */
const frames = (ms, f) => new Promise(res => {
  const t0 = performance.now();
  const step = now => { const k = Math.min(1, (now - t0) / ms); f(k); k < 1 ? requestAnimationFrame(step) : res(); };
  requestAnimationFrame(step);
});
// Scroll the paper so page `page`, points y0..y1, sits in the middle of the view (only if it is not already visible).
function reveal(page, y0, y1) {
  const svg = document.querySelector(`#p${page} svg`), paper = $("#paper"); if (!svg) return pause(0);
  const k = svg.getBoundingClientRect().height / svg.viewBox.baseVal.height;
  const top = svg.getBoundingClientRect().top - paper.getBoundingClientRect().top + paper.scrollTop;
  const a = top + y0 * k, b = top + y1 * k, view = paper.clientHeight;
  if (a >= paper.scrollTop + 40 && b <= paper.scrollTop + view - 40) return pause(0);
  paper.scrollTo({ top: Math.max(0, (a + b) / 2 - view / 2), behavior: "smooth" });
  return pause(450);
}
const place = (g, x, y) => g.setAttribute("transform", `translate(${x} ${y})`);
function tool(page, kind) {
  const svg = document.querySelector(`#p${page} svg`);
  const g = el("g", { class: "fx" }, svg);
  if (kind === "pen") {  // a slim pen, nib at (0,0), leaning right
    const h = el("g", { transform: "rotate(-35)" }, g);
    el("path", { d: "M0 0 L-1.6 -5 L1.6 -5 Z", fill: "#111" }, h);
    el("rect", { x: -1.6, y: -30, width: 3.2, height: 25, fill: "#fff", stroke: "#111", "stroke-width": .6 }, h);
  } else {  // eraser block
    const h = el("g", { transform: "rotate(-20)" }, g);
    el("rect", { x: -6, y: -9, width: 12, height: 18, rx: 2, fill: "#fff", stroke: "#111", "stroke-width": .7 }, h);
    el("line", { x1: -6, x2: 6, y1: 3, y2: 3, stroke: "#111", "stroke-width": .5 }, h);
  }
  return g;
}
async function eraseAnim(ev) {
  const g = document.querySelector(`.ink g[data-id="${ev.id}"]`);
  if (!g || !ev.bbox) { g && g.remove(); return; }
  await reveal(ev.page, ev.bbox[1], ev.bbox[3]);
  setAgent("erasing", `erasing on p${ev.page + 1}`);
  const [x0, y0, x1, y1] = ev.bbox, rows = Math.max(2, Math.round((y1 - y0) / 9));
  const er = tool(ev.page, "eraser");
  await frames(450 + rows * 120, k => {  // zigzag sweep, ink fading behind it
    const r = k * rows, row = Math.floor(r), f = r - row, dir = row % 2 ? -1 : 1;
    const x = dir > 0 ? x0 + (x1 - x0) * f : x1 - (x1 - x0) * f;
    place(er, x, y0 + (y1 - y0) * Math.min(1, (row + .5) / rows));
    g.style.opacity = 1 - k;
  });
  er.remove(); g.remove();
}
function lookAt(ev) {
  const svg = document.querySelector(`#p${ev.page} svg`); if (!svg) return;
  const [x0, y0, x1, y1] = ev.region;
  const whole = x0 <= 1 && y0 <= 1;
  setAgent("looking", whole ? `looking at p${ev.page + 1}` : `zooming into p${ev.page + 1}`);
  reveal(ev.page, whole ? 0 : y0, whole ? Math.min(y1, 400) : y1);
  const g = el("g", { class: "fx look" }, svg);
  const r = el("rect", { x: x0 + 2, y: y0 + 2, width: x1 - x0 - 4, height: y1 - y0 - 4, rx: 3 }, g);
  el("text", { x: x0 + 6, y: y0 - 3 < 8 ? y0 + 11 : y0 - 3 }, g).textContent = "◉ looking";
  g.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 250, fill: "forwards" });
  r.animate([{ strokeDashoffset: 0 }, { strokeDashoffset: -14 }], { duration: 700, iterations: 4 });
  setTimeout(() => g.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 400, fill: "forwards" }).finished.then(() => g.remove()), 2600);
}
function setAgent(state, text) {
  $("#agent").dataset.state = state;
  $("#status").textContent = text || state;
  if (state !== "thinking") $("#think").classList.remove("on");
}

// Everything the agent does to the paper plays in order, one at a time (a stroke never races an erase).
let mood = ["idle", "idle"];  // the agent's latest state, restored when the paper effects catch up
async function pump() {
  if (drawing) return; drawing = true;
  while (queue.length) { try { await queue.shift()(); } catch (e) { console.error(e); } }
  drawing = false; setAgent(...mood);
}
const later = f => { queue.push(f); pump(); };
const pause = ms => new Promise(r => setTimeout(r, ms));

/* ---------- editing: select, drag to move, delete, undo, rename ---------- */
let selected = null;
const edit = (op, args) => post("/edit", { op, ...(args || {}) });
function select(id) {
  selected = id;
  document.querySelectorAll(".ink g").forEach(g => g.classList.toggle("sel", g.dataset.id === id));
}
function startDrag(e, g, b) {
  e.preventDefault(); e.stopPropagation(); select(b.id);
  const svg = g.ownerSVGElement, m = svg.getScreenCTM().inverse();
  const at = ev => { const p = new DOMPoint(ev.clientX, ev.clientY).matrixTransform(m); return [p.x, p.y]; };
  const [sx, sy] = at(e); let dx = 0, dy = 0;
  g.classList.add("drag"); g.setPointerCapture(e.pointerId);
  const move = ev => { const [x, y] = at(ev); dx = x - sx; dy = y - sy; g.setAttribute("transform", `translate(${dx} ${dy})`); };
  const up = () => {
    g.removeEventListener("pointermove", move); g.removeEventListener("pointerup", up); g.classList.remove("drag");
    if (Math.hypot(dx, dy) > 1.5) edit("move", { block: b.id, dx, dy });
    else g.removeAttribute("transform");
  };
  g.addEventListener("pointermove", move); g.addEventListener("pointerup", up);
}
addEventListener("keydown", e => {
  if (e.target.closest("textarea, [contenteditable]")) return;
  if ((e.key === "Delete" || e.key === "Backspace") && selected) { e.preventDefault(); edit("erase", { block: selected }); select(null); }
  else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") { e.preventDefault(); edit("undo"); }
  else if (e.key === "Escape") select(null);
});
$("#undo").onclick = () => edit("undo");
$("#title").addEventListener("keydown", e => { if (e.key === "Enter") { e.preventDefault(); e.target.blur(); } });
$("#title").addEventListener("blur", e => {
  const t = e.target.textContent.trim();
  if (t && t !== state.title) edit("title", { title: t }); else e.target.textContent = state.title;
});

/* ---------- chat ---------- */
function addChat(it) {
  const log = $("#log");
  const d = document.createElement("div");
  d.className = "m " + it.role + (it.ok === false ? " err" : "");
  d.textContent = it.role === "thought" ? it.text.replace(/\*\*/g, "") : it.text;
  if (it.role === "thought") d.onclick = () => d.classList.toggle("open");
  log.insertBefore(d, $("#log .cursor"));
  log.scrollTop = log.scrollHeight;
}
function addConfirm(c) {
  const d = document.createElement("div"); d.className = "confirm"; d.id = "c" + c.id;
  d.textContent = c.detail;
  const row = document.createElement("div");
  for (const [label, ok] of [["yes", true], ["no", false]]) {
    const b = document.createElement("button"); b.textContent = label;
    b.onclick = () => post("/confirm", { id: c.id, ok });
    row.appendChild(b);
  }
  d.appendChild(row); $("#log").insertBefore(d, $("#log .cursor")); $("#log").scrollTop = 1e9;
}
function setBusy(b) {
  busy = b;
  $("#go").textContent = b ? "stop ■" : "send ↵";
  let c = $("#log .cursor");
  if (b && !c) { c = document.createElement("div"); c.className = "cursor"; c.textContent = "▍"; $("#log").appendChild(c); }
  if (!b && c) c.remove();
}

/* ---------- events ---------- */
function connect() {
  const es = new EventSource("/events");
  es.onmessage = m => {
    const ev = JSON.parse(m.data);
    if (ev.type === "state") {
      queue.length = 0;
      state = ev.doc; $("#title").textContent = state.title; renderPaper();
      $("#log").innerHTML = ""; ev.chat.forEach(addChat); setBusy(ev.busy); ev.confirm.forEach(addConfirm);
    } else if (ev.type === "doc") {
      later(() => { state = ev.doc; $("#title").textContent = state.title; bgv = Date.now(); renderPaper(); });
    } else if (ev.type === "block") {
      later(() => { state.blocks.push(ev.block); return drawBlock(ev.block, true); });
    } else if (ev.type === "look") later(() => { lookAt(ev); return pause(900); });
    else if (ev.type === "agent") {
      mood = ev.state === "thinking" ? ["thinking", "thinking…"]
           : ev.state === "acting" ? (mood[0] === "acting" ? mood : ["acting", ev.tools.map(t => t.replace(/_/g, " ")).join(", ")]) : ["idle", "idle"];
      if (ev.state === "thinking") $("#think").textContent = "";
      if (!drawing) setAgent(...mood);
    } else if (ev.type === "think") {
      const t = $("#think"); t.classList.add("on"); t.textContent += ev.delta.replace(/\*\*/g, ""); t.scrollTop = t.scrollHeight;
    } else if (ev.type === "erase") {
      later(() => { state.blocks = state.blocks.filter(b => b.id !== ev.id); return eraseAnim(ev); });
    } else if (ev.type === "chat") {
      addChat(ev.item);
      if (ev.item.role === "plan") { mood = ["acting", ev.item.text]; if (!drawing) setAgent(...mood); }
    }
    else if (ev.type === "busy") setBusy(ev.busy);
    else if (ev.type === "confirm") addConfirm(ev);
    else if (ev.type === "confirm_done") {
      const d = $("#c" + ev.id); if (d) { d.classList.add("done"); d.lastChild.textContent = ev.ok ? "approved" : "declined"; }
    }
  };
  es.onerror = () => { es.close(); setTimeout(connect, 1500); };
}

/* ---------- input ---------- */
const post = (url, body) => fetch(url, { method: "POST", body: JSON.stringify(body || {}) });
function send() {
  if (busy) return post("/stop");
  const t = $("#in").value.trim(); if (!t) return;
  $("#in").value = ""; post("/chat", { text: t });
}
$("#go").onclick = send;
$("#in").addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
});
$("#addpage").onclick = () => post("/page");
async function upload(files) {
  for (const f of files) await fetch("/upload?name=" + encodeURIComponent(f.name), { method: "POST", body: f });
}
$("#attach").onclick = () => $("#file").click();
$("#file").onchange = e => { upload(e.target.files); e.target.value = ""; };
let dragN = 0;
addEventListener("dragenter", e => { e.preventDefault(); dragN++; document.body.classList.add("drag"); });
addEventListener("dragleave", () => { if (--dragN <= 0) { dragN = 0; document.body.classList.remove("drag"); } });
addEventListener("dragover", e => e.preventDefault());
addEventListener("drop", e => { e.preventDefault(); dragN = 0; document.body.classList.remove("drag"); upload(e.dataTransfer.files); });
connect();
