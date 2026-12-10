"""The handwriting agent: one task - write content in this user's handwriting - with tools for each stage.

Tools are thin adapters over the `nbw` CLI (each call is a subprocess: heavy engine state, crashes and
timeouts stay out of the agent process; the CLI's one-line JSON is the contract). Plans live in a per-session
workspace. Publishing to Notability is the only effect outside the project and always needs confirmation.

Stages the model drives:
  adapt  sync_template -> adapt_layout -> style_status   (learn the user's glyphs and layout habits)
  write  capabilities / inspect_source -> preview -> save_plan -> build -> (fix warnings) -> publish
  memory remember / forget                               (preferences and lessons, kept across sessions)
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .loop import Agent
from .memory import MemoryStore
from .tools import ToolRegistry, params
from .trace import Trace

ROOT = Path(__file__).resolve().parents[3]
AGENT_DIR = ROOT / "data" / "agent"
RUNS_DIR = ROOT / "outputs" / "agent"
BANK = ROOT / "data" / "layout_fit" / "layout_bank.json"

INSTRUCTIONS = """\
You are a handwriting agent. Your single job: produce notes written in THIS user's own handwriting
(their Apple Pencil glyph card, laid out with their measured spacing habits) and, only when asked, put them
into Notability. You act through tools; you never claim a result a tool did not return.

Workflow
1. Understand the request. If it references a worksheet PDF or a note, call inspect_source to get pages and
   writable zones (page is 612x792 pt). Call capabilities once if unsure what can be written.
2. Write the content as LaTeX lines (you solve/compose; the engine only renders). Unsure syntax -> preview.
3. save_plan, then build. Read `warn` and fix it before finishing:
   missing = glyph the card lacks (rewrite it), shrunk = line too long (split it),
   overflow = spilled to a continuation page (acceptable or move region), stripped = token removed.
4. publish only if the user asked to put it into Notability (it asks the user to confirm).
5. Final answer: what was written, where the files are (build dir / sheet.png), remaining warnings.

Adaptation (when the user asks to (re)learn their handwriting or style data is missing):
sync_template pulls their template note and rebuilds the glyph card (run dry first); adapt_layout measures
their spacing/size/script habits from past notes (slow, minutes); style_status reports what is learned.

LaTeX rules: matplotlib mathtext subset + \\text{}, aligned, cases, pmatrix; no $ signs. Cannot write CJK or
'#'. Keep lines <= ~70 chars, short student style (\\Rightarrow over prose), box the final answer
({"t": "...", "box": true}; \\boxed is not supported). Do not put \\sqrt in integral limits (name it: \\int_{t_0}^{a}, then t_0=\\sqrt{2}).

Memory: remember durable facts (preferences, corrections the user makes, adaptation results); not task content.
Plan preferences go under 'plan.<field>' keys (plan.grid_blank, plan.fontsize, plan.folder) - they are applied
to every new plan automatically. Other keys are short snake_case.
"""


class NbwError(RuntimeError):
    pass


def nbw(*args: str, timeout: float = 600.0) -> Any:
    """Run one nbw command; return its JSON. Non-zero exit -> NbwError with the CLI's own message."""
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    r = subprocess.run([str(ROOT / ".venv" / "bin" / "python"), "-W", "ignore", "-m", "notability_ai.cli", *args],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
    data = None
    if lines:
        try:
            data = json.loads(lines[-1])
        except json.JSONDecodeError:
            pass
    if r.returncode != 0:
        msg = (data or {}).get("error") if isinstance(data, dict) else None
        raise NbwError(msg or (r.stderr.strip().splitlines() or ["nbw failed"])[-1][:600])
    if data is None:
        raise NbwError(f"nbw {args[0]} printed no JSON")
    return data


def _plan_schema() -> Dict[str, Any]:
    line = {"description": "LaTeX string, or {t, box?, indent?, fs?}"}
    flow = {"type": "object", "required": ["page", "region", "lines"], "properties": {
        "page": {"type": "integer", "description": "0-based page index"},
        "region": {"description": "[x0,y0,x1,y1] in pt, or \"below\" (under composed images)"},
        "label": {"type": "string"},
        "lines": {"type": "array", "items": line}}}
    return {"type": "object", "required": ["title", "flows"], "properties": {
        "title": {"type": "string"},
        "folder": {"type": "string"},
        "src_pdf": {"type": "string", "description": "absolute path of a worksheet PDF to write on"},
        "compose": {"type": "array", "description": "pages built from images: [{images:[{path,width_pt}]}]; "
                                                   "omit both src_pdf and compose for one blank page"},
        "grid_blank": {"type": "boolean"},
        "fontsize": {"type": "number"},
        "seed": {"type": "integer"},
        "layout": {"type": "boolean", "description": "apply the user's layout bank (default true when learned)"},
        "redact": {"type": "array"},
        "overlay": {"type": "array"},
        "flows": {"type": "array", "items": flow}}}


def build_tools(workspace: Path, memory: MemoryStore) -> ToolRegistry:
    reg = ToolRegistry()
    workspace.mkdir(parents=True, exist_ok=True)

    def plan_path(name: str) -> Path:
        if not name or any(c in name for c in "/\\") or name.startswith("."):
            raise ValueError("plan name must be a simple file stem")
        return workspace / f"{name}.json"

    @reg.tool("What the glyph card can write: characters, ligatures, and what is not writable.")
    def capabilities() -> Any:
        return nbw("glyphs")

    @reg.tool("Open a worksheet PDF (absolute path) or a Notability note (title or id): page images and "
              "writable zones [x0,y0,x1,y1] in pt.", params(["src"], src={"type": "string"}))
    def inspect_source(src: str) -> Any:
        return nbw("inspect", src, timeout=300)

    @reg.tool("Render a few LaTeX lines to a scratch page to check glyph coverage and fit. Returns warnings "
              "and the PNG path (for the user).",
              params(["lines"], lines={"type": "array", "items": {"type": "string"}},
                     layout={"type": "boolean", "description": "apply the learned layout (default true)"},
                     fontsize={"type": "number"}))
    def preview(lines: List[str], layout: bool = True, fontsize: float = 13.0) -> Any:
        args = ["try", *lines, "--fs", str(fontsize)]
        if layout and BANK.exists():
            args.append("--layout")
        return nbw(*args)

    @reg.tool("Save a page plan into the workspace (overwrites same name). Paths in the plan must be absolute.",
              params(["name", "plan"], name={"type": "string", "description": "file stem, e.g. hw2"},
                     plan=_plan_schema()))
    def save_plan(name: str, plan: Dict[str, Any]) -> Any:
        p = plan_path(name)
        plan = {k: v for k, v in plan.items() if v is not None}
        for key, v in memory.entries.items():  # remembered plan defaults: key "plan.<field>"
            if key.startswith("plan."):
                plan.setdefault(key[5:], v["value"])
        plan.setdefault("layout", BANK.exists())
        if not plan.get("src_pdf") and not plan.get("compose"):
            plan["compose"] = [{"images": []}]
        plan["out"] = f"{name}.ntb"
        p.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
        return {"plan": str(p), "lines": sum(len(f["lines"]) for f in plan["flows"]), "layout": plan["layout"]}

    @reg.tool("Build a saved plan into a native note + previews. Returns pages, sheet.png path and `warn`.",
              params(["name"], name={"type": "string"}))
    def build(name: str) -> Any:
        p = plan_path(name)
        if not p.exists():
            raise FileNotFoundError(f"no plan {name!r}; call save_plan first")
        res = nbw("build", str(p), timeout=900)
        if not res.get("strokes"):
            res["problem"] = "nothing was written (0 strokes): check flow page indices and regions"
        return res

    @reg.tool("Import a built plan into Notability (replaces older notes with the same title in that folder). "
              "Needs the user's confirmation; use only when the user asked for it.",
              params(["name"], name={"type": "string"}), confirm=True)
    def publish(name: str) -> Any:
        p = plan_path(name)
        if not (workspace / f"{name}.ntb").exists():
            raise FileNotFoundError(f"{name}.ntb not built; call build first")
        return nbw("publish", str(p), timeout=300)

    @reg.tool("Pull the user's template note from Notability and rebuild the glyph card. dry=true writes to a "
              "scratch copy (inspect the log first).", params([], dry={"type": "boolean"}))
    def sync_template(dry: bool = True) -> Any:
        return nbw("card-sync", *(["--dry"] if dry else []), timeout=900)

    @reg.tool("Learn the user's layout habits from their past notes: refit=true re-measures every line "
              "(slow, ~10 min), then rebuilds the layout bank with held-out validation.",
              params([], refit={"type": "boolean"}))
    def adapt_layout(refit: bool = False) -> Any:
        out: Dict[str, Any] = {}
        if refit:
            fit = nbw("fit-layout", timeout=3600)
            out["fit"] = {k: fit.get(k) for k in ("lines", "fitted", "lines_ok", "units", "units_ok", "symbols_covered", "qa")}
        stats = nbw("layout-stats", timeout=1800)
        out["bank"] = {k: stats.get(k) for k in ("bank", "chart", "samples", "heldout", "loso_size")}
        return out

    @reg.tool("What has been learned so far: glyph card and layout bank presence, sizes and dates.")
    def style_status() -> Any:
        card = ROOT / "data" / "penmark_card" / "personal_card.json"

        def info(p: Path) -> Optional[Dict[str, Any]]:
            return {"path": str(p), "updated": time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime))} if p.exists() else None

        res: Dict[str, Any] = {"glyph_card": info(card), "layout_bank": info(BANK)}
        if res["glyph_card"]:
            res["glyph_card"]["symbols"] = len(json.loads(card.read_text(encoding="utf-8"))["symbols"])
        if res["layout_bank"]:
            meta = json.loads(BANK.read_text(encoding="utf-8")).get("_meta", {})
            res["layout_bank"]["meta"] = {k: v for k, v in meta.items() if not isinstance(v, (list, dict))}
        return res

    @reg.tool("Store a durable fact about the user (preference, correction, adaptation result). "
              "Keys 'plan.<field>' (e.g. plan.fontsize, plan.folder, plan.grid_blank) become defaults of every new plan.",
              params(["key", "value"], key={"type": "string"}, value={"description": "any JSON value"},
                     source={"type": "string", "description": "why / where it came from"}))
    def remember(key: str, value: Any, source: str = "") -> Any:
        return memory.remember(key, value, source)

    @reg.tool("Delete a remembered fact.", params(["key"], key={"type": "string"}))
    def forget(key: str) -> Any:
        return memory.forget(key)

    return reg


def make_agent(model, session: Optional[str] = None, confirm=None, on_event=None, max_steps: int = 40) -> Agent:
    session = session or time.strftime("%Y%m%d-%H%M%S")
    run_dir = RUNS_DIR / session
    memory = MemoryStore(AGENT_DIR / "memory.json")
    return Agent(model=model, tools=build_tools(run_dir, memory), instructions=INSTRUCTIONS, memory=memory,
                 max_steps=max_steps, confirm=confirm, trace=Trace(run_dir / "trace.jsonl"), on_event=on_event)
