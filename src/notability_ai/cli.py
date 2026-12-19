"""nbw — agent-facing CLI for writing in the user's handwriting into Notability.

Every command prints one compact JSON line on stdout. Workflow:
  nbw inspect <pdf | note title/id>   -> page PNGs + writable zones (+ note's ink/attachments)
  nbw try "<latex>" ...               -> render snippets, report missing glyphs (quick check)
  nbw build plan.json                 -> .ntb + p<N>.png + sheet.png + warnings
  nbw publish plan.json               -> import into Notability folder, trash older same-title notes
  nbw score                           -> naturalness AUC (0.5 = indistinguishable from real)
  nbw fidelity [--knobs J]            -> line-level fidelity gate: does the ink still read as the LaTeX? (vision + glyphs)
  nbw fidelity --export-blind DIR --configs NAME=J ...   -> shuffled blind sheets + key.json for human/agent readers
  nbw glyphs | nbw verify | nbw card-sync [--dry]
  nbw adapt | nbw audit | nbw practice <syms> --name N   -> learn layout habits, find weak glyphs, practice sheet
  nbw agent "<task>"                  -> LLM agent that drives the commands above (OpenAI API)
  nbw studio [--session NAME]         -> local web studio: paper left, chat right, live handwriting
  nbw agent-eval [--k 3]              -> end-to-end agent evaluation on evals/tasks.json
  nbw manage-eval [--only ID ...]     -> manager-agent evaluation on a fake account (evals/manager_tasks.json)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from notability_ai.paths import CARD, CARD_SHEET, DEFAULT_FOLDER, MASTER_NOTE, OUTPUTS, PENMARK, PY, ROOT, SCRIPTS, notability_bin


class CliError(Exception):
    """A failed command. `payload` (if set) is emitted as the JSON line on stdout, else `str(e)` goes to stderr."""

    def __init__(self, msg: str, payload: dict | None = None):
        super().__init__(msg)
        self.payload = payload


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):  # raise instead of exiting, so run() is safe to call in-process
        raise CliError(message)


def _emit(obj: Any) -> None:
    print(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))


def _nb() -> str:
    exe = notability_bin()
    if exe is None:
        raise CliError("notability CLI not found (expected ~/.cargo/bin/notability)")
    return exe


def _nb_json(*args: str) -> Any:
    r = subprocess.run([_nb(), *args, "--format", "json"], capture_output=True, text=True)
    if r.returncode != 0:
        raise CliError(f"notability {' '.join(args[:2])} failed: {(r.stderr or r.stdout).strip()[:400]}")
    return json.loads(r.stdout)


def _walk(o: Any):
    if isinstance(o, dict):
        yield o
        for v in o.values():
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)


# ---------------------------------------------------------------- inspect
def cmd_inspect(a) -> dict:
    import fitz

    from notability_ai.handwriting.pdf_layout import detect_pdf_writable_regions

    name = Path(a.src).stem if Path(a.src).expanduser().exists() else a.src
    out = Path(a.out or (OUTPUTS / "_inspect" / name.replace("/", "_"))).resolve()
    out.mkdir(parents=True, exist_ok=True)
    res: dict = {"dir": str(out), "note_paths": "pngs/assets are relative to dir"}
    src = Path(a.src).expanduser()
    pdf = src if src.exists() else None
    if pdf is None:  # Notability note reference
        info = _nb_json("files", "export", a.src, "--to", "source-pdf", "--to", "pdf", "--no-label", "--out", str(out))
        files = [f for d in _walk(info) for f in d.get("files", []) if isinstance(f, str)]
        res["note"] = next((d.get("title") for d in _walk(info) if d.get("title")), a.src)
        srcs = [f for f in files if f.endswith(".source.pdf")]
        res["ink_pdf"] = next((f for f in files if f.endswith(".pdf") and not f.endswith(".source.pdf")), None)
        if srcs:
            pdf = Path(srcs[0])
        else:
            assets = _nb_json("files", "export", a.src, "--to", "assets", "--out", str(out / "assets"))
            res["assets"] = [str(Path(f).relative_to(out)) for d in _walk(assets) for f in d.get("files", []) if isinstance(f, str)]
            res["hint"] = "no worksheet PDF: problems are in assets/ink_pdf; use plan.compose with asset images"
            pdf = Path(res["ink_pdf"]) if res["ink_pdf"] else None
    if pdf is None:
        return res
    res["pdf"] = str(pdf)
    doc = fitz.open(str(pdf))
    pngs = []
    for i, pg in enumerate(doc):
        p = out / f"page{i + 1}.png"
        pg.get_pixmap(dpi=a.dpi).save(str(p))
        pngs.append(p.name)
    res["size"] = [round(doc[0].rect.width), round(doc[0].rect.height)]
    res["pngs"] = pngs
    zones = []
    for pg in detect_pdf_writable_regions(str(pdf)):
        for z in pg.get("zones", []):
            zones.append({"page": z["page"], "rect": [round(z["x0"]), round(z["y0"]), round(z["x1"]), round(z["y1"])], "after": z.get("after_text", "")[:60]})
        for k, b in (pg.get("inline_blanks") or {}).items():
            zones.append({"page": pg["page"], "field": k, "rect": [round(b["x0"]), round(b["y0"]), round(b["x1"]), round(b["y1"])]})
    res["zones"] = zones
    return res


# ---------------------------------------------------------------- build / try
def cmd_build(a) -> dict:
    from notability_ai.handwriting.flow import build

    try:
        return build(a.plan, out=a.out, previews=not a.no_preview)
    except ValueError as e:
        raise CliError(str(e), payload={"error": str(e)}) from e


def cmd_try(a) -> dict:
    from notability_ai.handwriting.flow import build

    d = OUTPUTS / "_try"
    d.mkdir(parents=True, exist_ok=True)
    plan = {
        "title": "try",
        "out": "try.ntb",
        "compose": [{"images": []}],
        "fontsize": a.fs,
        "seed": a.seed,
        "layout": bool(a.layout),
        "flows": [{"page": 0, "region": [62, 40, 562, 760], "label": "try", "lines": a.latex}],
    }
    (d / "try.json").write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    try:
        r = build(str(d / "try.json"))
    except ValueError as e:
        raise CliError(str(e), payload={"error": str(e)}) from e
    return {"png": str(d / "try" / "p1.png"), "pages": r["pages"], "warn": r["warn"]}


# ---------------------------------------------------------------- publish
def _folder_notes(folder: str) -> list[dict]:
    data = _nb_json("notes", "list", "--folder", folder)
    return [{"id": d["id"], "title": d["title"]} for d in _walk(data) if "id" in d and "title" in d]


def cmd_publish(a) -> dict:
    target = Path(a.target).expanduser().resolve()
    if target.suffix == ".json":
        plan = json.loads(target.read_text(encoding="utf-8"))
        ntb = Path(plan.get("out") or target.with_suffix(".ntb").name)
        ntb = ntb if ntb.is_absolute() else (target.parent / ntb).resolve()
        title, folder = a.title or plan["title"], a.folder or plan.get("folder", DEFAULT_FOLDER)
    else:
        ntb, title, folder = target, a.title, a.folder or DEFAULT_FOLDER
        if not title:
            raise CliError("--title is required when publishing a .ntb directly")
    if not ntb.exists():
        raise CliError(f"{ntb} not found; run `nbw build` first")
    old = [n["id"] for n in _folder_notes(folder) if n["title"] == title]
    if a.dry:  # what a real publish would do, without doing it
        return {"title": title, "folder": folder, "ntb": str(ntb), "would_trash": [] if a.keep_old else old}
    info = _nb_json("files", "import", "ntb", str(ntb), "--title", title, "--folder", folder)
    new_id = next((d["id"] for d in _walk(info) if "id" in d), None)
    if not new_id:
        raise CliError(f"import returned no note id: {json.dumps(info)[:300]}")
    trashed = []
    if not a.keep_old:
        for oid in old:
            if oid != new_id:
                _nb_json("notes", "delete", oid, "--yes")
                trashed.append(oid)
    return {"id": new_id, "title": title, "folder": folder, "trashed": trashed}


# ---------------------------------------------------------------- misc
def cmd_glyphs(a) -> dict:
    card = json.loads(CARD.read_text(encoding="utf-8"))["symbols"]
    singles = sorted(k for k in card if len(k) == 1)
    return {
        "symbols": len(card),
        "chars": "".join(singles),
        "ligatures": sorted(k for k in card if len(k) > 1),
        "not_writable": "CJK text, '#', and any char not listed (drawn as a placeholder dash; reported in warn.missing)",
    }


def _run_job(args: list[str]) -> tuple:
    r = subprocess.run([PY, "-W", "ignore", *args], cwd=ROOT, capture_output=True, text=True)
    return r, [ln for ln in (r.stdout + r.stderr).splitlines() if ln.strip()]


LINT_TARGETS = ["src", "tests", "benchmarks", "scripts"]


def cmd_verify(a) -> dict:
    res = {}
    lint_ok, lint_key = True, ""
    for sub in (["check", *LINT_TARGETS], ["format", "--check", *LINT_TARGETS]):
        r, lines = _run_job(["-m", "ruff", *sub])
        lint_ok &= r.returncode == 0
        lint_key = lines[-1] if lines else ""
    res["lint"] = {"ok": lint_ok, "summary": lint_key.strip()[:120]}
    tests = {
        "tests": "tests/test_pipeline.py",
        "agent": "tests/test_agent.py",
        "layout_apply": "tests/test_layout_apply.py",
        "naturalness": "tests/test_naturalness.py",
        "studio": "tests/test_studio.py",
        "golden": "tests/test_golden.py",
        "route2": "tests/test_route2.py",
        "diagram": "tests/test_diagram.py",
        "circuit": "tests/test_circuit.py",
        "course": "tests/test_course.py",
        "extract": "tests/test_extract.py",
        "cloud": "tests/test_cloud.py",
        "manager": "tests/test_manager.py",
        "manager_eval": "tests/test_manager_eval.py",
    }
    for k, f in tests.items():
        r, lines = _run_job(["-m", "pytest", f])  # -q and no:cacheprovider come from pyproject addopts
        key = next((ln for ln in reversed(lines) if re.search(r"\b\d+ (passed|failed|errors?)\b", ln)), lines[-1] if lines else "")
        res[k] = {"ok": r.returncode == 0, "summary": key.strip()[:120]}
    for k, script in {"boss100": "benchmarks/run_boss_100_pdf.py", "paper3": "benchmarks/run_paper_3_pdf.py"}.items():
        r, lines = _run_job([script])
        key = next((ln for pat in ("SCOREBOARD", "PASSED", "DONE") for ln in lines if pat in ln), lines[-1] if lines else "")
        ok = r.returncode == 0 and ("SCOREBOARD" not in key or ("FALLBACK=0" in key and "ERROR=0" in key))
        res[k] = {"ok": ok, "summary": key.strip()[:120]}
    if not all(v["ok"] for v in res.values()):
        raise CliError("verify failed", payload=res)
    return res


def _knobs_arg(arg: str | None):
    """--knobs value (inline JSON object, or a path to a JSON file) on top of env NBW_KNOBS -> Knobs."""
    from notability_ai.handwriting import engine_knobs

    if not arg:
        return engine_knobs.current()
    txt = arg
    if not arg.lstrip().startswith("{"):
        p = Path(arg).expanduser()
        if not p.is_file():
            raise CliError(f"--knobs is neither a JSON object nor an existing file: {arg!r}")
        txt = p.read_text(encoding="utf-8")
    try:
        return engine_knobs.from_json(txt, base=engine_knobs.current())
    except ValueError as e:
        raise CliError(str(e)) from e


def cmd_fidelity(a) -> dict:
    try:
        import torch  # noqa: F401
    except ImportError as e:
        raise CliError("torch missing: run `uv sync --extra ml` in the project") from e
    from notability_ai.handwriting import engine_knobs
    from notability_ai.handwriting.fidelity import export_blind
    from notability_ai.handwriting.fidelity import run as fidelity_run

    if a.export_blind:
        if not a.configs:
            raise CliError("--export-blind needs --configs NAME=KNOBS ...")
        configs: dict[str, dict] = {}
        for spec in a.configs:
            name, sep, val = spec.partition("=")
            if not sep or not name or name in configs:
                raise CliError(f"--configs entries are unique NAME=KNOBS (JSON object, file path or LEGACY), got {spec!r}")
            val = json.dumps(engine_knobs.LEGACY) if val == "LEGACY" else val
            configs[name] = engine_knobs.overrides(_knobs_arg(val) if val.strip() else engine_knobs.current())
        return export_blind(configs, Path(a.export_blind).expanduser(), seeds=a.seeds, seed=a.seed, layout=a.layout, n=a.n, per_sheet=a.per_sheet)
    with engine_knobs.use(_knobs_arg(a.knobs)):
        overrides = engine_knobs.overrides()
    return fidelity_run(
        overrides,
        layout=a.layout,
        n=a.n,
        seed=a.seed,
        seeds=a.seeds,
        votes=a.votes,
        vision=not a.no_vision,
        model=a.model,
        effort=a.effort,
        batch=a.batch,
        legib=not a.no_legib,
    )


def cmd_score(a) -> dict:
    try:
        import torch  # noqa: F401
    except ImportError as e:
        raise CliError("torch missing: run `uv sync --extra ml` in the project") from e
    from notability_ai.handwriting import engine_knobs
    from notability_ai.handwriting.naturalness import score, score_v2

    knobs = _knobs_arg(a.knobs)
    with engine_knobs.use(knobs):
        v2 = any(x is not None for x in (a.seeds, a.note_split, a.pairs_file, a.layout)) or a.diag_feats or a.no_label_fix or a.no_augment
        if not v2:  # legacy protocol; seed: engine rng + split; real subset is fixed
            return {**score(limit=a.limit or 4000, epochs=a.epochs, seed=a.seed, repeats=a.repeats), **({"knobs": engine_knobs.overrides()} if a.knobs else {})}
        return score_v2(
            split=a.note_split or "all",
            seeds=a.seeds or 5,
            seed=a.seed,
            epochs=a.epochs,
            pairs_file=a.pairs_file,
            label_fix=not a.no_label_fix,
            augment=not a.no_augment,
            layout=a.layout,
            diag_feats=a.diag_feats,
        )


def cmd_fit_layout(a) -> dict:
    from notability_ai.handwriting.layout_fit import qa_sheet, requalify, run

    res = requalify() if a.requalify else run(limit=a.limit, workers=a.workers)
    res["qa"] = str(qa_sheet())
    return res


def cmd_layout_stats(a) -> dict:
    from notability_ai.handwriting.layout_stats import build_all

    res = build_all()
    if not a.full:  # compact: headline numbers + top 5 engine-vs-user gaps per quantity
        res["engine_vs_user"] = {q: v[:5] for q, v in res["engine_vs_user"].items()}
        res["heldout"] = {q: {k: v for k, v in d.items() if k != "levels"} for q, d in res["heldout"].items()}
        res["note"] = "heldout bias_*/mae = [engine, bank(engine+residual)(, coverage)]; lengths in line x-heights"
    return res


def cmd_card_sync(a) -> dict:
    """Pull a filled template note (default: the master template) and ingest it into the glyph card.
    Non-dry runs back the card up first (data/penmark_card/backups/)."""
    import time

    exp = PENMARK / "exports" / (a.note or MASTER_NOTE).replace("/", "_")
    exp.mkdir(parents=True, exist_ok=True)
    _nb_json("files", "export", a.note or MASTER_NOTE, "--to", "ntb", "--out", str(exp))
    ntb = max(exp.glob("*.ntb"), key=lambda p: p.stat().st_mtime)
    card = CARD
    sheet = CARD_SHEET
    backup = None
    if a.dry:
        d = OUTPUTS / "_card_dry"
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(card, d / "personal_card.json")
        card, sheet = d / "personal_card.json", d / "personal_card_sheet.png"
    else:
        bdir = PENMARK / "backups"
        bdir.mkdir(parents=True, exist_ok=True)
        backup = bdir / f"personal_card.{time.strftime('%Y%m%d-%H%M%S')}.json"
        shutil.copy(card, backup)
    spec = a.spec or str(PENMARK / "master_spec.json")
    r = subprocess.run(
        [
            PY,
            "-W",
            "ignore",
            str(SCRIPTS / "ingest_template_ntb.py"),
            str(ntb),
            "--spec",
            spec,
            "--card",
            str(card),
            "--sheet",
            str(sheet),
            "--merge",
            a.merge,
            "--id-prefix",
            "tpl" if not a.note else "prac_" + "".join(c if c.isalnum() else "_" for c in a.note),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    tail = [ln for ln in (r.stdout + r.stderr).splitlines() if ln.strip()][-3:]
    out = {"ok": r.returncode == 0, "ntb": str(ntb), "card": str(card), "sheet": str(sheet), "backup": str(backup) if backup else None, "log": tail}
    if r.returncode != 0:
        raise CliError("card-sync failed", payload=out)
    return out


def cmd_audit(a) -> dict:
    from notability_ai.handwriting.adapt import audit

    return audit(top=a.top)


def cmd_practice(a) -> dict:
    from notability_ai.handwriting.adapt import make_practice_sheet

    try:
        return make_practice_sheet(a.symbols, a.name)
    except ValueError as e:
        raise CliError(str(e), payload={"error": str(e)}) from e


def cmd_adapt(a) -> dict:
    """Re-learn layout habits from all past notes, then audit the card: fit-layout -> layout-stats -> audit."""
    from notability_ai.handwriting.adapt import audit, profile
    from notability_ai.handwriting.layout_fit import run
    from notability_ai.handwriting.layout_stats import build_all

    fit = run(workers=a.workers)
    stats = build_all()
    return {
        "fit": {k: fit.get(k) for k in ("lines", "fitted", "lines_ok", "units_ok", "symbols_covered")},
        "bank": stats["bank"],
        "chart": stats["chart"],
        "heldout": {q: {k: v for k, v in d.items() if k.startswith("bias")} for q, d in stats["heldout"].items()},
        "audit": audit(),
        "profile": profile(),
    }


def _agent_cwd() -> None:
    """Agent tools run nbw in-process; their relative paths are repo-relative (as when nbw ran with cwd=ROOT)."""
    os.chdir(ROOT)


def cmd_course_add(a) -> dict:
    from notability_ai.course import default_index

    return default_index().add([Path(p).resolve() for p in a.pdfs])


def cmd_course_search(a) -> dict:
    from notability_ai.course import default_index

    res = default_index().search(a.query, a.k)
    for h in res["hits"]:
        h["text"] = h["text"][:200]
    return res


def cmd_agent(a) -> dict:
    _agent_cwd()
    from notability_ai.agent.handwriting import make_agent
    from notability_ai.agent.llm import make_model

    def confirm(name: str, args: dict, detail: str) -> bool:
        if a.yes:
            return True
        if not sys.stdin.isatty():
            return False
        what = detail or json.dumps(args, ensure_ascii=False)
        return input(f"\n[agent] {name}: {what}\nallow? [y/N] ").strip().lower() == "y"

    def show(kind: str, d: dict) -> None:
        if kind == "turn" and d["content"]:
            print(f"[{d['step']}] {d['content'][:400]}", file=sys.stderr)
        elif kind == "tool":
            print(f"[{d['step']}] {'ok ' if d['ok'] else 'ERR'} {d['name']} ({d['seconds']}s) {d['result'][:200]}", file=sys.stderr)

    model = make_model(a.provider, a.model, api=a.api, effort=a.effort)
    agent = make_agent(model, session=a.session, confirm=confirm, on_event=None if a.quiet else show, max_steps=a.max_steps)
    res = agent.run(a.task)
    return {**res.summary(), "model": model.name, "trace": str(agent.trace.path)}


def cmd_manage(a) -> dict:
    _agent_cwd()
    from notability_ai.agent.llm import make_model
    from notability_ai.manager.agent import make_agent

    def confirm(name: str, args: dict, detail: str) -> bool:
        if a.yes:
            return True
        if not sys.stdin.isatty():
            return False
        return input(f"\n[manager] {name}: {detail or json.dumps(args, ensure_ascii=False)}\nallow? [y/N] ").strip().lower() == "y"

    def show(kind: str, d: dict) -> None:
        if kind == "turn" and d["content"]:
            print(f"[{d['step']}] {d['content'][:400]}", file=sys.stderr)
        elif kind == "tool":
            print(f"[{d['step']}] {'ok ' if d['ok'] else 'ERR'} {d['name']} ({d['seconds']}s) {d['result'][:200]}", file=sys.stderr)

    model = make_model(a.provider, a.model, api=a.api, effort=a.effort)
    agent = make_agent(model, session=a.session, confirm=confirm, on_event=None if a.quiet else show, max_steps=a.max_steps)
    res = agent.run(a.task)
    return {**res.summary(), "model": model.name, "trace": str(agent.trace.path)}


def cmd_studio(a) -> None:
    _agent_cwd()
    import webbrowser

    from notability_ai.agent.llm import make_model
    from notability_ai.studio.server import serve
    from notability_ai.studio.session import Studio

    model = lambda: make_model(a.provider, a.model, api=a.api, effort=a.effort)  # noqa: E731
    studio = Studio(a.session, model, extractor=None if a.no_auto_memory else model)
    srv = serve(studio, a.port)
    url = f"http://127.0.0.1:{a.port}/"
    if a.say:  # hand-off from the manager agent: the note to edit and what to do on it
        studio.send(f"Open the Notability note {a.note!r} (open_cloud_note), then: {a.say}" if a.note else a.say)
    print(json.dumps({"url": url, "session": str(studio.dir)}), flush=True)
    if not a.no_open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def cmd_manage_eval(a) -> dict:
    _agent_cwd()
    from notability_ai.agent.llm import make_model
    from notability_ai.manager.evaluate import run as run_evals

    log = (lambda s: None) if a.quiet else (lambda s: print(s, file=sys.stderr, flush=True))
    return run_evals(lambda: make_model(a.provider, a.model, effort=a.effort), a.only, log=log)


def cmd_studio_eval(a) -> dict:
    _agent_cwd()
    from notability_ai.agent.llm import make_model
    from notability_ai.studio.evaluate import run as run_evals

    log = (lambda s: None) if a.quiet else (lambda s: print(s, file=sys.stderr, flush=True))
    return run_evals(lambda: make_model(a.provider, a.model, effort=a.effort), a.only, log=log)


def cmd_agent_eval(a) -> dict:
    _agent_cwd()
    from notability_ai.agent.evaluate import load_tasks
    from notability_ai.agent.evaluate import run as run_evals
    from notability_ai.agent.llm import make_model

    tasks = load_tasks(only=a.only)
    if a.regrade:
        from notability_ai.agent.evaluate import regrade

        return regrade(Path(a.regrade), load_tasks())
    log = (lambda s: None) if a.quiet else (lambda s: print(s, file=sys.stderr))
    return run_evals(lambda: make_model(a.provider, a.model, api=a.api, effort=a.effort), tasks, k=a.k, max_steps=a.max_steps, log=log)


def _parser() -> argparse.ArgumentParser:
    ap = _Parser(prog="nbw", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("inspect", help="PDF or Notability note -> page PNGs + writable zones")
    s.add_argument("src")
    s.add_argument("--out")
    s.add_argument("--dpi", type=int, default=100)
    s.set_defaults(fn=cmd_inspect)
    s = sub.add_parser("build", help="plan.json -> .ntb + previews + sheet.png + warn")
    s.add_argument("plan")
    s.add_argument("--out")
    s.add_argument("--no-preview", action="store_true")
    s.set_defaults(fn=cmd_build)
    s = sub.add_parser("try", help="render LaTeX lines to one PNG to check glyphs/layout")
    s.add_argument("latex", nargs="+")
    s.add_argument("--fs", type=float, default=13.0)
    s.add_argument("--layout", action="store_true", help="apply the user's layout bank (spacing/size/scripts)")
    s.add_argument("--seed", type=int, default=1)
    s.set_defaults(fn=cmd_try)
    s = sub.add_parser("publish", help="import plan's .ntb (or a .ntb + --title) into Notability")
    s.add_argument("target")
    s.add_argument("--title")
    s.add_argument("--folder")
    s.add_argument("--keep-old", action="store_true", help="do not trash older notes with the same title")
    s.add_argument("--dry", action="store_true", help="report title/folder/notes that would be trashed; change nothing")
    s.set_defaults(fn=cmd_publish)
    sub.add_parser("glyphs", help="list what the handwriting card can write").set_defaults(fn=cmd_glyphs)
    sub.add_parser("verify", help="tests + Boss-100 + Paper-3 regression").set_defaults(fn=cmd_verify)
    s = sub.add_parser("score", help="naturalness: real-vs-engine detector AUC (0.5 = indistinguishable; lower is better)")
    s.add_argument("--limit", type=int, help="v1: real lines used (default 4000)")
    s.add_argument("--epochs", type=int, default=8)
    s.add_argument("--seed", type=int, default=0, help="v1: engine + split seed; v2: first CRN seed")
    s.add_argument("--repeats", type=int, default=3, help="v1: detectors trained per run (AUC averaged)")
    s.add_argument("--knobs", help="engine knobs JSON on top of env NBW_KNOBS, e.g. '{\"damp_gain\": 0.5}'")
    v2 = s.add_argument_group("v2 protocol (any of these selects it: fixed pairs, CRN seeds, sliced/pessimistic AUC)")
    v2.add_argument("--seeds", type=int, help="CRN seeds seed..seed+N-1 (default 5)")
    v2.add_argument("--note-split", choices=["opt", "audit", "harvest", "all"], help="tune on opt, report on audit")
    v2.add_argument("--pairs-file", help="restrict the universe to these line ids (one per line or a JSON list)")
    v2.add_argument("--layout", type=float, metavar="VARIABILITY", help="render with the production layout bank (flow default 0.35)")
    v2.add_argument("--diag-feats", action="store_true", help="add interpretable feature KS / single-feature AUC report")
    v2.add_argument("--no-label-fix", action="store_true", help="raw OCR labels (old baseline)")
    v2.add_argument("--no-augment", action="store_true", help="no pen-width/blur training augmentation")
    s.set_defaults(fn=cmd_score)
    s = sub.add_parser("fidelity", help="line-level fidelity gate: baseline vs --knobs on the fixed probe set (vision verdicts + glyph legibility)")
    s.add_argument("--knobs", help="engine knobs (inline JSON object or JSON file path) on top of env NBW_KNOBS")
    s.add_argument("--layout", type=float, metavar="VARIABILITY", help="render with the production layout bank")
    s.add_argument("--n", type=int, help="first N probes only (stress lines first; default all)")
    s.add_argument("--seed", type=int, default=0, help="first CRN seed (line key f'{seed}:{id}', as in nbw score)")
    s.add_argument("--seeds", type=int, default=3, help="CRN seeds seed..seed+N-1 (3 = ship decision; 1 = quick look)")
    s.add_argument("--votes", type=int, default=3, help="independent vision verdicts per line (majority)")
    s.add_argument("--effort", default="low", choices=["none", "low", "medium", "high"], help="vision model reasoning effort")
    s.add_argument("--model", help="vision model id (default: provider default / $NBW_LLM_MODEL)")
    s.add_argument("--batch", type=int, default=8, help="lines per vision request")
    s.add_argument("--no-vision", action="store_true", help="render + legibility + sheet only (no API calls)")
    s.add_argument("--no-legib", action="store_true", help="skip the glyph classifier")
    s.add_argument("--export-blind", metavar="DIR", help="no gate: write shuffled blind sheets (DIR/sheets) + DIR/key.json")
    s.add_argument("--configs", nargs="+", metavar="NAME=KNOBS", help="--export-blind configs (knobs: JSON, file path or LEGACY)")
    s.add_argument("--per-sheet", type=int, default=10, help="--export-blind rows per sheet")
    s.set_defaults(fn=cmd_fidelity)
    s = sub.add_parser("fit-layout", help="fit engine layout onto every real line -> data/layout_fit/fits.jsonl + qa.png")
    s.add_argument("--limit", type=int)
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--requalify", action="store_true", help="re-apply acceptance thresholds to existing fits (no refit)")
    s.set_defaults(fn=cmd_fit_layout)
    s = sub.add_parser("layout-stats", help="build the user's layout bank from fits.jsonl -> data/layout_fit/layout_bank.json + validation")
    s.add_argument("--full", action="store_true", help="include backoff levels and top-12 gaps")
    s.set_defaults(fn=cmd_layout_stats)
    s = sub.add_parser("card-sync", help="pull a filled template note from Notability and re-ingest the card")
    s.add_argument("--dry", action="store_true", help="write to outputs/_card_dry instead of the live card")
    s.add_argument("--note", help="template note title/id (default: the master template)")
    s.add_argument("--spec", help="cell spec of that template (default: master_spec.json)")
    s.add_argument(
        "--merge",
        choices=["replace", "auto"],
        default="replace",
        help="replace: filled symbols replace their variants; auto: replace only if >= 6 filled, else add",
    )
    s.set_defaults(fn=cmd_card_sync)
    s = sub.add_parser("audit", help="glyph card weaknesses from the user's notes: missing / few variants / mismatch")
    s.add_argument("--top", type=int, default=15)
    s.set_defaults(fn=cmd_audit)
    s = sub.add_parser("practice", help="make a practice template note for symbols (data/practice/<name>/)")
    s.add_argument("symbols", nargs="+")
    s.add_argument("--name", required=True)
    s.set_defaults(fn=cmd_practice)
    s = sub.add_parser("adapt", help="re-learn layout habits from all past notes and audit the card (~15 min)")
    s.add_argument("--workers", type=int, default=8)
    s.set_defaults(fn=cmd_adapt)
    s = sub.add_parser("course-add", help="index lecture PDFs for the studio agent's search_course (data/course/)")
    s.add_argument("pdfs", nargs="+")
    s.set_defaults(fn=cmd_course_add)
    s = sub.add_parser("course-search", help="what search_course returns for a query")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=4)
    s.set_defaults(fn=cmd_course_search)
    s = sub.add_parser("agent", help="run the handwriting agent on a task (progress on stderr, summary JSON on stdout)")
    s.add_argument("task")
    s.add_argument("--provider", choices=["openai", "nvidia"], default="openai", help="model provider (keys: ~/.secrets/<provider>.env)")
    s.add_argument("--model", help="model id (default per provider, or $NBW_LLM_MODEL)")
    s.add_argument("--api", choices=["chat", "responses"], help="wire format (default: responses; gpt-6 needs it for tools + reasoning)")
    s.add_argument("--effort", choices=["none", "low", "medium", "high", "xhigh"], help="reasoning effort (model default if unset)")
    s.add_argument("--session", help="workspace name under outputs/agent/ (default: timestamp)")
    s.add_argument("--max-steps", type=int, default=40)
    s.add_argument("--yes", action="store_true", help="approve side effects (publish) without asking")
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(fn=cmd_agent)
    s = sub.add_parser("manage", help="note-management agent: drives the notability CLI over your library (progress on stderr, summary JSON on stdout)")
    s.add_argument("task")
    s.add_argument("--session")
    s.add_argument("--provider", choices=["openai", "nvidia"], default="openai", help="model provider (keys: ~/.secrets/<provider>.env)")
    s.add_argument("--model")
    s.add_argument("--api", choices=["chat", "responses"])
    s.add_argument("--effort", choices=["none", "low", "medium", "high", "xhigh"])
    s.add_argument("--max-steps", type=int, default=40)
    s.add_argument("--yes", action="store_true", help="approve confirm-gated actions (trash, sharing, quota, bulk moves) without asking")
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(fn=cmd_manage)
    s = sub.add_parser("studio", help="local web studio: paper + chat, the agent writes live")
    s.add_argument("--session", default="default", help="data/studio/<session> (paper, uploads, chat)")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--provider", choices=["openai", "nvidia"], default="openai", help="model provider (keys: ~/.secrets/<provider>.env)")
    s.add_argument("--model")
    s.add_argument("--api", choices=["chat", "responses"])
    s.add_argument("--effort", choices=["none", "low", "medium", "high", "xhigh"])
    s.add_argument("--no-open", action="store_true")
    s.add_argument("--note", help="Notability note (id/title) the first message refers to")
    s.add_argument("--say", help="first message to the agent, sent on start")
    s.add_argument("--no-auto-memory", action="store_true", help="do not learn preferences from chat messages automatically")
    s.set_defaults(fn=cmd_studio)
    s = sub.add_parser(
        "manage-eval", help="run the manager agent on evals/manager_tasks.json against a fake account, grade final state (never touches the real library)"
    )
    s.add_argument("--only", nargs="+", help="task ids")
    s.add_argument("--provider", choices=["openai", "nvidia"], default="openai")
    s.add_argument("--model")
    s.add_argument("--effort", choices=["none", "low", "medium", "high", "xhigh"])
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(fn=cmd_manage_eval)
    s = sub.add_parser("studio-eval", help="run the studio agent on evals/studio_tasks.json, grade the paper (never publishes)")
    s.add_argument("--only", nargs="+", help="task ids")
    s.add_argument("--provider", choices=["openai", "nvidia"], default="openai")
    s.add_argument("--model")
    s.add_argument("--effort", choices=["none", "low", "medium", "high", "xhigh"])
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(fn=cmd_studio_eval)
    s = sub.add_parser("agent-eval", help="run the agent on evals/tasks.json, grade final state (never publishes)")
    s.add_argument("--k", type=int, default=1, help="attempts per task (pass^k)")
    s.add_argument("--regrade", help="re-grade a stored eval dir with the current checks (no model calls)")
    s.add_argument("--only", nargs="+", help="task ids")
    s.add_argument("--provider", choices=["openai", "nvidia"], default="openai", help="model provider (keys: ~/.secrets/<provider>.env)")
    s.add_argument("--model")
    s.add_argument("--api", choices=["chat", "responses"])
    s.add_argument("--effort", choices=["none", "low", "medium", "high", "xhigh"])
    s.add_argument("--max-steps", type=int, default=30)
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(fn=cmd_agent_eval)
    return ap


def run(argv: list[str]) -> dict:
    """Parse nbw arguments and run the command in-process; returns its result. Failures raise CliError."""
    a = _parser().parse_args(argv)
    return a.fn(a)


def main(argv=None) -> None:
    try:
        res = run(sys.argv[1:] if argv is None else list(argv))
    except CliError as e:
        if e.payload is not None:
            _emit(e.payload)
        else:
            print(str(e), file=sys.stderr)
        sys.exit(1)
    if res is not None:
        _emit(res)


if __name__ == "__main__":
    main()
