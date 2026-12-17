const $ = s => document.querySelector(s);
const NS = "http://www.w3.org/2000/svg";
let state = { pages: [], blocks: [] }, busy = false, bgv = Date.now();
const queue = []; let drawing = false;
let curSpeed = 1;  // animation pace: 1 = real time; >1 while catching up after a burst; Infinity = appear instantly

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
  if (!animate || !isFinite(curSpeed)) return;  // far behind the live edge: ink appears at once, no fake pen lag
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
const frames = (ms, f) => new Promise(res => {  // ms is RAW duration; curSpeed is applied here, once
  const lim = ms / curSpeed;
  if (!isFinite(lim) || lim < 1) { f(1); res(); return; }
  const t0 = performance.now();
  const step = now => { const k = Math.min(1, (now - t0) / lim); f(k); k < 1 ? requestAnimationFrame(step) : res(); };
  requestAnimationFrame(step);
});
// Scroll the paper so page `page`, points y0..y1, sits in the middle of the view (only if it is not already visible).
function reveal(page, y0, y1) {
  const svg = document.querySelector(`#p${page} svg`), paper = $("#paper"); if (!svg) return pause(0);
  const k = svg.getBoundingClientRect().height / svg.viewBox.baseVal.height;
  const top = svg.getBoundingClientRect().top - paper.getBoundingClientRect().top + paper.scrollTop;
  const a = top + y0 * k, b = top + y1 * k, view = paper.clientHeight;
  if (a >= paper.scrollTop + 40 && b <= paper.scrollTop + view - 40) return pause(0);
  const fast = !isFinite(curSpeed) || curSpeed >= 4;  // catching up: jump, don't glide past the action
  paper.scrollTo({ top: Math.max(0, (a + b) / 2 - view / 2), behavior: fast ? "auto" : "smooth" });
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
  if (!isFinite(curSpeed)) { g.remove(); return; }  // catching up: vanish now, sweep later-seen erases keep the show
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

// Everything the agent does to the paper plays in order, one at a time (a stroke never races an erase) —
// but the queue must not fall minutes behind a bursting agent: pace scales with how long an item waited.
let mood = ["idle", "idle"];  // the agent's latest state, restored when the paper effects catch up
async function pump() {
  if (drawing) return; drawing = true;
  while (queue.length) {
    const item = queue.shift();
    const lag = performance.now() - item.at;
    curSpeed = lag > 8000 ? Infinity : lag > 4000 ? 5 : lag > 1500 ? 2.5 : 1;
    try { await item.f(); } catch (e) { console.error(e); }
  }
  curSpeed = 1; drawing = false; setAgent(...mood);
}
const later = f => { queue.push({ f, at: performance.now() }); pump(); };
const pause = ms => new Promise(r => setTimeout(r, isFinite(curSpeed) ? ms / curSpeed : 0));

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
function pretty(v) {
  if (v == null) return "";
  let o = v;
  if (typeof v === "string") { try { o = JSON.parse(v); } catch (e) { return v.slice(0, 4000); } }
  const s = typeof o === "string" ? o : JSON.stringify(o, null, 2);
  return s.length > 4000 ? s.slice(0, 4000) + " …[truncated]" : s;
}

function addChat(it) {
  const log = $("#log");
  const d = document.createElement("div");
  d.className = "m " + it.role + (it.ok === false ? " err" : "");
  d.textContent = it.role === "thought" ? it.text.replace(/\*\*/g, "") : it.text;
  if (it.role === "thought") d.onclick = () => d.classList.toggle("open");
  if (it.role === "tool") {
    if (it.seconds != null) d.textContent += ` · ${it.seconds}s`;
    if (it.args !== undefined || it.result !== undefined) {
      const b = document.createElement("button");
      b.className = "tdbtn"; b.textContent = "details";
      const pre = document.createElement("pre");
      pre.className = "tdetail"; pre.hidden = true;
      pre.textContent = `args: ${pretty(it.args)}\n\nresult: ${pretty(it.result)}`;
      b.onclick = () => { pre.hidden = !pre.hidden; log.scrollTop = log.scrollHeight; };
      d.appendChild(document.createTextNode(" "));
      d.appendChild(b);
      d.appendChild(pre);
    }
  }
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

/* ---------- panels: memory & trace ---------- */
let memEntries = [], panelWhat = null;
const memBadge = () => { $("#memCount").textContent = memEntries.length ? ` (${memEntries.length})` : ""; };
const parseVal = s => { try { return JSON.parse(s); } catch (e) { return s; } };
const valText = v => typeof v === "string" ? v : JSON.stringify(v, null, 2);

function openPanel(what) {
  panelWhat = what;
  const p = $("#panel");
  p.hidden = false;
  $("#panelTitle").textContent = what === "memory" ? "memory — what the agent remembers" : "trace — recent agent run";
  if (what === "memory") renderMemory(); else renderTrace();
}
$("#panelClose").onclick = () => { $("#panel").hidden = true; panelWhat = null; };
$("#memBtn").onclick = () => panelWhat === "memory" && !$("#panel").hidden ? $("#panelClose").click() : openPanel("memory");
$("#traceBtn").onclick = () => panelWhat === "trace" && !$("#panel").hidden ? $("#panelClose").click() : openPanel("trace");

function renderMemory() {
  const body = $("#panelBody");
  body.innerHTML = "";
  const add = document.createElement("div");
  add.className = "madd";
  const ki = document.createElement("input"); ki.placeholder = "key (e.g. plan.fontsize)"; ki.className = "minput";
  const vi = document.createElement("textarea"); vi.placeholder = "value — JSON or plain text"; vi.rows = 2; vi.className = "minput";
  const ab = document.createElement("button"); ab.textContent = "remember";
  ab.onclick = async () => {
    const k = ki.value.trim(); if (!k) return;
    const r = await post("/memory", { op: "remember", key: k, value: parseVal(vi.value) });
    const j = await r.json(); if (j.entries) { memEntries = j.entries; memBadge(); }
    ki.value = ""; vi.value = "";
  };
  add.append(ki, vi, ab);
  body.appendChild(add);
  if (!memEntries.length) {
    const e = document.createElement("div"); e.className = "mmeta pad"; e.textContent = "nothing remembered yet";
    body.appendChild(e); return;
  }
  memEntries.forEach(en => {
    const row = document.createElement("div"); row.className = "mentry";
    const k = document.createElement("div"); k.className = "mkey"; k.textContent = en.key;
    const v = document.createElement("div"); v.className = "mval"; v.textContent = valText(en.value);
    const meta = document.createElement("div"); meta.className = "mmeta";
    meta.textContent = [en.source, en.updated].filter(Boolean).join(" · ");
    const acts = document.createElement("div"); acts.className = "macts";
    const ed = document.createElement("button"); ed.textContent = "edit";
    const del = document.createElement("button"); del.textContent = "forget";
    ed.onclick = () => {
      const ta = document.createElement("textarea"); ta.className = "minput"; ta.rows = 3; ta.value = valText(en.value);
      const save = document.createElement("button"); save.textContent = "save";
      const cancel = document.createElement("button"); cancel.textContent = "cancel";
      save.onclick = async () => {
        const r = await post("/memory", { op: "remember", key: en.key, value: parseVal(ta.value) });
        const j = await r.json(); if (j.entries) { memEntries = j.entries; memBadge(); }
      };
      cancel.onclick = renderMemory;
      row.replaceChildren(k, ta, meta, acts);
      acts.replaceChildren(save, cancel);
    };
    del.onclick = async () => {
      if (!confirm(`Forget ${en.key}? The agent will no longer see it.`)) return;
      const r = await post("/memory", { op: "forget", key: en.key });
      const j = await r.json(); if (j.entries) { memEntries = j.entries; memBadge(); }
    };
    acts.append(ed, del);
    row.append(k, v, meta, acts);
    body.appendChild(row);
  });
}

const tokenTotal = u => {
  if (!u) return 0;
  if (typeof u.total_tokens === "number") return u.total_tokens;
  return Object.entries(u).filter(([k]) => k.endsWith("tokens")).reduce((a, [, v]) => a + (v || 0), 0);
};

async function renderTrace() {
  const body = $("#panelBody");
  let evs = [];
  try { evs = (await (await fetch("/trace")).json()).events || []; } catch (e) { /* server busy: keep old rows */ }
  body.innerHTML = "";
  const tools = evs.filter(e => e.kind === "tool");
  const failed = tools.filter(e => !e.ok).length;
  const secs = tools.reduce((a, e) => a + (e.seconds || 0), 0);
  const toks = evs.filter(e => e.kind === "turn").reduce((a, e) => a + tokenTotal(e.usage), 0);
  const sum = document.createElement("div"); sum.className = "tsum";
  sum.textContent = `${tools.length} tool calls · ${failed} failed · ${secs.toFixed(1)}s in tools · ${toks.toLocaleString()} tokens`;
  const refr = document.createElement("button"); refr.textContent = "refresh";
  refr.onclick = renderTrace;
  sum.appendChild(document.createTextNode(" "));
  sum.appendChild(refr);
  body.appendChild(sum);
  if (!evs.length) {
    const e = document.createElement("div"); e.className = "mmeta pad"; e.textContent = "no trace yet — send the agent a task";
    body.appendChild(e); return;
  }
  evs.forEach(e => {
    const row = document.createElement("div"); row.className = "trow";
    let s = "";
    if (e.kind === "start") s = `start · ${e.model || ""} · ${(e.task || "").slice(0, 80)}`;
    else if (e.kind === "model_call") s = `step ${e.step} · model thinking…`;
    else if (e.kind === "turn") s = `step ${e.step} · model replied · ${tokenTotal(e.usage).toLocaleString()} tokens` + (e.calls && e.calls.length ? ` · calls: ${e.calls.map(c => c.name).join(", ")}` : "");
    else if (e.kind === "tool") s = `step ${e.step} · ${e.name} · ${e.ok ? "ok" : "FAILED"} · ${e.seconds}s`;
    else if (e.kind === "end") s = `end · ${e.status} · ${e.steps} steps · ${e.tool_calls} calls · ${e.failed_calls} failed`;
    else s = e.kind;
    row.textContent = s;
    if (e.kind === "tool" && !e.ok) row.classList.add("fail");
    if (e.kind === "tool" && e.arguments) {
      const pre = document.createElement("pre"); pre.className = "tdetail"; pre.hidden = true;
      pre.textContent = `args: ${pretty(e.arguments)}\n\nresult: ${pretty(e.result)}`;
      const b = document.createElement("button"); b.className = "tdbtn"; b.textContent = "details";
      b.onclick = () => { pre.hidden = !pre.hidden; };
      row.appendChild(document.createTextNode(" "));
      row.appendChild(b);
      row.appendChild(pre);
    }
    body.appendChild(row);
  });
  body.scrollTop = body.scrollHeight;
}

/* ---------- replay: re-play a recorded run (tool calls + drawing, stroke by stroke) ---------- */
let chatItems = [], replaying = false, replayStop = false, liveBuffer = [];

async function replayStep(ev) {
  if (ev.type === "chat") { addChat(ev.item); await pause(280); }
  else if (ev.type === "block") { state.blocks.push(ev.block); await drawBlock(ev.block, true); }
  else if (ev.type === "look") { lookAt(ev); await pause(800); }
  else if (ev.type === "agent") {
    if (ev.state === "thinking") { mood = ["thinking", "thinking…"]; $("#think").textContent = ""; }
    else if (ev.state === "acting") { if (mood[0] !== "acting") mood = ["acting", ev.tools.map(t => t.replace(/_/g, " ")).join(", ")]; }
    else mood = ["idle", "idle"];
    setAgent(...mood); await pause(150);
  }
  else if (ev.type === "think") {
    const t = $("#think"); t.classList.add("on"); t.textContent += ev.delta.replace(/\*\*/g, ""); await pause(15);
  }
  else if (ev.type === "doc") {
    state.pages = ev.doc.pages; state.title = ev.doc.title; $("#title").textContent = state.title;
    renderPaper(); await pause(200);
  }
  else if (ev.type === "erase") { state.blocks = state.blocks.filter(b => b.id !== ev.id); await eraseAnim(ev); }
  else if (ev.type === "confirm") { addConfirm(ev); }
}

async function playReplay() {
  if (replaying) { replayStop = true; return; }
  let evs = [];
  try { evs = (await (await fetch("/replay")).json()).events || []; } catch (e) { /* server busy */ }
  if (!evs.length) { setAgent("idle", "no recorded run to replay"); return; }
  replaying = true; replayStop = false;
  const btn = $("#replayBtn"); btn.textContent = "■ stop";
  const savedState = state, savedChat = chatItems;
  state = { title: savedState.title, pages: savedState.pages, blocks: [] };
  chatItems = [];
  $("#log").innerHTML = ""; renderPaper(); setBusy(false); setAgent("thinking", "replaying…");
  try {
    curSpeed = 2.2;  // watchable pace: frames()/pause() apply it everywhere (live catch-up is separate, in pump)
    for (const ev of evs) { if (replayStop) break; await replayStep(ev); }
  } finally {
    curSpeed = 1;
    replaying = false;
    btn.textContent = "▶ replay";
    state = savedState; chatItems = savedChat;
    renderPaper();
    $("#log").innerHTML = ""; chatItems.forEach(addChat);
    setAgent("idle", "idle");
    const buf = liveBuffer; liveBuffer = [];
    buf.forEach(handleEvent);
  }
}
$("#replayBtn").onclick = () => playReplay();

/* ---------- events ---------- */
function handleEvent(ev) {
  if (ev.type === "state") {
      queue.length = 0;
      state = ev.doc; $("#title").textContent = state.title; renderPaper();
      memEntries = ev.memory || []; memBadge();
      chatItems = ev.chat || [];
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
      chatItems.push(ev.item); addChat(ev.item);
      if (ev.item.role === "plan") { mood = ["acting", ev.item.text]; if (!drawing) setAgent(...mood); }
      if (ev.item.role === "tool" && panelWhat === "trace" && !$("#panel").hidden) renderTrace();
    }
    else if (ev.type === "busy") setBusy(ev.busy);
    else if (ev.type === "confirm") addConfirm(ev);
    else if (ev.type === "confirm_done") {
      const d = $("#c" + ev.id); if (d) { d.classList.add("done"); d.lastChild.textContent = ev.ok ? "approved" : "declined"; }
    } else if (ev.type === "memory") {
      memEntries = ev.entries || []; memBadge();
      if (panelWhat === "memory" && !$("#panel").hidden) renderMemory();
    }
}

function connect() {
  const es = new EventSource("/events");
  es.onmessage = m => {
    const ev = JSON.parse(m.data);
    if (replaying) { liveBuffer.push(ev); return; }  // a replay owns the paper; live events follow after
    handleEvent(ev);
  };
  es.onerror = () => { es.close(); setTimeout(connect, 1500); };
}

/* ---------- input ---------- */
const post = (url, body) => fetch(url, { method: "POST", body: JSON.stringify(body || {}) });
function send() {
  if (replaying) return;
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
if (new URLSearchParams(location.search).has("replay")) setTimeout(() => playReplay(), 900);  // ?replay=1: watch the recorded run on open
