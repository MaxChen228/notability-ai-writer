"""The handwriting agent: one task - write content in this user's handwriting - with tools for each stage.

Tools are thin adapters over the `nbw` CLI (each call is a subprocess: heavy engine state, crashes and
timeouts stay out of the agent process; the CLI's one-line JSON is the contract). Plans live in a per-session
workspace. Publishing to Notability is the only effect outside the project and always needs confirmation.

Stages the model drives:
  adapt  style_status, adapt_layout, sync_template, audit_card -> make/publish_practice_sheet -> ingest_practice
  write  capabilities / inspect_source -> preview -> save_plan -> build -> (fix warnings) -> publish
  memory remember / forget                               (preferences and lessons, kept across sessions)
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional

from ..adapt import profile
from ..paths import AGENT_DATA, DATA, LAYOUT_BANK, OUTPUTS, PY, ROOT
from .loop import Agent
from .memory import MemoryStore
from .tools import ToolRegistry, params
from .trace import Trace

RUNS_DIR = OUTPUTS / "agent"

LATEX_RULES = """\
LaTeX rules: matplotlib mathtext subset + \\text{}, aligned, cases, pmatrix; no $ signs. Cannot write CJK or
'#'. Keep lines <= ~70 chars, short student style (\\Rightarrow over prose), box the final answer
({"t": "...", "box": true}; \\boxed is not supported). Do not put \\sqrt in integral limits (name it: \\int_{t_0}^{a}, then t_0=\\sqrt{2}).\
"""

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

Adaptation (when the user asks to (re)learn their handwriting, or style data is missing/stale):
- style_status: what is learned. adapt_layout: measure spacing/size/script habits from past notes (slow).
- sync_template: rebuild the glyph card from their master template note (dry first, then for real).
- audit_card -> make_practice_sheet(suggested symbols) -> publish_practice_sheet -> (user fills it on the iPad)
  -> ingest_practice (dry first, then for real). Choose practice symbols from the audit evidence and say why.

{LATEX_RULES}

Memory: remember durable facts (preferences, corrections the user makes, adaptation results); not task content.
Plan preferences go under 'plan.<field>' keys (plan.grid_blank, plan.fontsize, plan.folder) - they are applied
to every new plan automatically. Other keys are short snake_case.
""".replace("{LATEX_RULES}", LATEX_RULES)


class NbwError(RuntimeError):
    pass


def nbw(*args: str, timeout: float = 600.0) -> Any:
    """Run one nbw command; return its JSON. Non-zero exit -> NbwError with the CLI's own message."""
    r = subprocess.run([PY, "-W", "ignore", "-m", "notability_ai.cli", *args],
                       cwd=ROOT, capture_output=True, text=True, timeout=timeout)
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


def drop_nulls(v: Any) -> Any:
    """Models send null for "not given" at any depth; the plan file should not carry them."""
    if isinstance(v, dict):
        return {k: drop_nulls(x) for k, x in v.items() if x is not None}
    if isinstance(v, list):
        return [drop_nulls(x) for x in v if x is not None]
    return v


LINE_SCHEMA: Dict[str, Any] = {"anyOf": [
        {"type": "string", "description": "one LaTeX line"},
        {"type": "object", "required": ["t"], "additionalProperties": False, "properties": {
            "t": {"type": "string", "description": "LaTeX"}, "box": {"type": "boolean", "description": "draw a box (final answer)"},
            "indent": {"type": "number"}, "fs": {"type": "number"}}}]}


def _plan_schema() -> Dict[str, Any]:
    line = LINE_SCHEMA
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


class _HandwritingTools:
    """Tool handlers bound to one run's workspace and remembered facts."""

    def __init__(self, workspace: Path, memory: MemoryStore):
        self.workspace = workspace
        self.memory = memory

    def _plan_path(self, name: str) -> Path:
        if not name or any(c in name for c in "/\\") or name.startswith("."):
            raise ValueError("plan name must be a simple file stem")
        return self.workspace / f"{name}.json"

    def _built_ntb(self, name: str) -> Path:
        p, ntb = self._plan_path(name), self.workspace / f"{name}.ntb"
        if not ntb.exists():
            raise FileNotFoundError(f"{name}.ntb not built; call build first")
        if p.stat().st_mtime > ntb.stat().st_mtime:
            raise RuntimeError(f"plan {name!r} changed after the last build; build again before publishing")
        return ntb

    def _practice_files(self, name: str) -> Dict[str, Path]:
        d = DATA / "practice" / name
        f = {"ntb": d / f"Practice-{name}.ntb", "spec": d / "spec.json"}
        if not f["ntb"].exists():
            raise FileNotFoundError(f"no practice sheet {name!r}; call make_practice_sheet first")
        return f

    def describe_publish(self, name: str) -> str:
        self._built_ntb(name)
        d = nbw("publish", str(self._plan_path(name)), "--dry", timeout=120)
        trash = f"; moves {len(d['would_trash'])} older note(s) with this title to the trash" if d["would_trash"] else ""
        return f"import '{d['title']}' into Notability folder '{d['folder']}'{trash}"

    # --- glyph card and capabilities ---
    def capabilities(self) -> Any:
        return nbw("glyphs")

    def audit_card(self, top: int = 15) -> Any:
        return nbw("audit", "--top", str(top), timeout=900)

    def sync_template(self, dry: bool = True) -> Any:
        return nbw("card-sync", *(["--dry"] if dry else []), timeout=900)

    def ingest_practice(self, name: str, dry: bool = True) -> Any:
        f = self._practice_files(name)
        return nbw("card-sync", "--note", f["ntb"].stem, "--spec", str(f["spec"]), "--merge", "auto",
                   *(["--dry"] if dry else []), timeout=900)

    def make_practice_sheet(self, symbols: List[str], name: str) -> Any:
        return nbw("practice", "--name", name, "--", *symbols, timeout=300)

    def publish_practice_sheet(self, name: str) -> Any:
        f = self._practice_files(name)
        return nbw("publish", str(f["ntb"]), "--title", f["ntb"].stem, timeout=300)

    def adapt_layout(self, refit: bool = False) -> Any:
        out: Dict[str, Any] = {}
        if refit:
            fit = nbw("fit-layout", timeout=3600)
            out["fit"] = {k: fit.get(k) for k in ("lines", "fitted", "lines_ok", "units", "units_ok", "symbols_covered", "qa")}
        stats = nbw("layout-stats", timeout=1800)
        out["bank"] = {k: stats.get(k) for k in ("bank", "chart", "samples", "heldout", "loso_size")}
        return out

    def style_status(self) -> Any:
        return profile()

    # --- write and publish ---
    def inspect_source(self, src: str) -> Any:
        return nbw("inspect", src, timeout=300)

    def preview(self, lines: List[str], layout: bool = True, fontsize: float = 13.0) -> Any:
        flags = ["--fs", str(fontsize), *(["--layout"] if layout and LAYOUT_BANK.exists() else [])]
        return nbw("try", *flags, "--", *lines)  # "--": lines such as "-2x=4" are not options

    def save_plan(self, name: str, plan: Dict[str, Any]) -> Any:
        p = self._plan_path(name)
        plan = drop_nulls(plan)
        for key, v in self.memory.entries.items():  # remembered plan defaults: key "plan.<field>"
            if key.startswith("plan."):
                plan.setdefault(key[5:], v["value"])
        plan.setdefault("layout", LAYOUT_BANK.exists())
        if not plan.get("src_pdf") and not plan.get("compose"):
            plan["compose"] = [{"images": []}]
        plan["out"] = f"{name}.ntb"
        p.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
        return {"plan": str(p), "lines": sum(len(f["lines"]) for f in plan["flows"]), "layout": plan["layout"]}

    def build(self, name: str) -> Any:
        p = self._plan_path(name)
        if not p.exists():
            raise FileNotFoundError(f"no plan {name!r}; call save_plan first")
        res = nbw("build", str(p), timeout=900)
        if not res.get("strokes"):
            res["problem"] = "nothing was written (0 strokes): check flow page indices and regions"
        missing = (res.get("warn") or {}).get("missing")
        if missing:
            res["must_fix"] = (f"these were drawn as placeholder dashes: {sorted(missing)}. Rewrite or remove them, "
                               "build again, and tell the user what was left out (CJK cannot be written).")
        return res

    def publish(self, name: str) -> Any:
        self._built_ntb(name)
        return nbw("publish", str(self._plan_path(name)), timeout=300)

    def remember(self, key: str, value: Any, source: str = "") -> Any:
        return self.memory.remember(key, value, source)

    def forget(self, key: str) -> Any:
        return self.memory.forget(key)


class _ToolSpec(NamedTuple):
    fn: Callable[..., Any]
    description: str
    parameters: Optional[Dict[str, Any]] = None
    confirm: Any = False
    describe: Optional[Callable[..., str]] = None


def _tool_specs(t: _HandwritingTools) -> List[_ToolSpec]:
    """Declarations of every tool the model sees, in registration order."""
    return [
        _ToolSpec(t.capabilities,
                  "What the glyph card can write: characters, ligatures, and what is not writable."),
        _ToolSpec(t.inspect_source,
                  "Open a worksheet PDF (absolute path) or a Notability note (title or id): page images and "
                  "writable zones [x0,y0,x1,y1] in pt.",
                  params(["src"], src={"type": "string"})),
        _ToolSpec(t.preview,
                  "Render a few LaTeX lines to a scratch page to check glyph coverage and fit. Returns warnings "
                  "and the PNG path (for the user).",
                  params(["lines"], lines={"type": "array", "items": {"type": "string"}},
                         layout={"type": "boolean", "description": "apply the learned layout (default true)"},
                         fontsize={"type": "number"})),
        _ToolSpec(t.save_plan,
                  "Save a page plan into the workspace (overwrites same name). Paths in the plan must be absolute.",
                  params(["name", "plan"], name={"type": "string", "description": "file stem, e.g. hw2"},
                         plan=_plan_schema())),
        _ToolSpec(t.build,
                  "Build a saved plan into a native note + previews. Returns pages, sheet.png path and `warn`.",
                  params(["name"], name={"type": "string"})),
        _ToolSpec(t.publish,
                  "Import a built plan into Notability (older notes with the same title in that folder go to the "
                  "trash). Needs the user's confirmation; use only when the user asked for it.",
                  params(["name"], name={"type": "string"}), confirm=True, describe=t.describe_publish),
        _ToolSpec(t.sync_template,
                  "Pull the user's master template note from Notability and rebuild the glyph card. dry=true (default) "
                  "writes a scratch copy - inspect its log first; dry=false replaces the live card (backed up, asks the "
                  "user).",
                  params([], dry={"type": "boolean"}),
                  confirm=lambda a: a.get("dry", True) is False,
                  describe=lambda dry=True: "rebuild the live glyph card from the master template note (a backup is kept)"),
        _ToolSpec(t.audit_card,
                  "Find where the glyph card is weak, from the user's own notes: symbols their notes need but the card "
                  "lacks, symbols with few variants, and card glyphs that match their real writing worst. Returns a "
                  "suggested practice list.",
                  params([], top={"type": "integer"})),
        _ToolSpec(t.make_practice_sheet,
                  "Make a practice template note for up to 30 symbols (10 boxes each, same guide lines as the master "
                  "template). Returns its files and a page preview; publish it with publish_practice_sheet.",
                  params(["symbols", "name"], symbols={"type": "array", "items": {"type": "string"}},
                         name={"type": "string", "description": "letters/digits/-/_ only"})),
        _ToolSpec(t.publish_practice_sheet,
                  "Put a practice sheet into Notability for the user to fill on the iPad (asks the user).",
                  params(["name"], name={"type": "string"}), confirm=True,
                  describe=lambda name: f"import practice sheet 'Practice-{name}' into Notability folder 'Handwriting AI'"),
        _ToolSpec(t.ingest_practice,
                  "Read a filled practice sheet back from Notability into the glyph card. dry=true (default) writes a "
                  "scratch copy; dry=false updates the live card (backed up, asks the user). A symbol filled 6+ times "
                  "replaces its old variants, fewer are added to them.",
                  params(["name"], name={"type": "string"}, dry={"type": "boolean"}),
                  confirm=lambda a: a.get("dry", True) is False,
                  describe=lambda name, dry=True: f"update the live glyph card from the filled 'Practice-{name}' note (backup kept)"),
        _ToolSpec(t.adapt_layout,
                  "Learn the user's layout habits from their past notes: refit=true re-measures every line "
                  "(slow, ~10 min), then rebuilds the layout bank with held-out validation.",
                  params([], refit={"type": "boolean"})),
        _ToolSpec(t.style_status,
                  "What has been learned so far: glyph card (symbols, variants) and layout bank (date, settings)."),
        _ToolSpec(t.remember,
                  "Store a durable fact about the user (preference, correction, adaptation result). "
                  "Keys 'plan.<field>' (e.g. plan.fontsize, plan.folder, plan.grid_blank) become defaults of every new plan.",
                  params(["key", "value"], key={"type": "string"}, value={"description": "any JSON value"},
                         source={"type": "string", "description": "why / where it came from"})),
        _ToolSpec(t.forget,
                  "Delete a remembered fact.",
                  params(["key"], key={"type": "string"})),
    ]


def build_tools(workspace: Path, memory: MemoryStore) -> ToolRegistry:
    reg = ToolRegistry()
    workspace.mkdir(parents=True, exist_ok=True)
    tools = _HandwritingTools(workspace, memory)
    for spec in _tool_specs(tools):
        reg.tool(spec.description, spec.parameters, spec.confirm, spec.describe)(spec.fn)
    return reg


def make_agent(model, session: Optional[str] = None, confirm=None, on_event=None, max_steps: int = 40,
               run_dir: Optional[Path] = None, memory_path: Optional[Path] = None) -> Agent:
    """run_dir: workspace + trace (default outputs/agent/<session>); memory_path: default the user's real memory
    (evaluations pass a throwaway one so they neither read nor change it)."""
    run_dir = run_dir or RUNS_DIR / (session or time.strftime("%Y%m%d-%H%M%S"))
    memory = MemoryStore(memory_path or AGENT_DATA / "memory.json")
    return Agent(model=model, tools=build_tools(run_dir, memory), instructions=INSTRUCTIONS, memory=memory,
                 max_steps=max_steps, confirm=confirm, trace=Trace(run_dir / "trace.jsonl"), on_event=on_event)
