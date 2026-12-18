"""End-to-end evaluation of the studio agent (evals/studio_tasks.json), graded on the final state, not on what
the model says: the paper, the tool trace and the memory. Every run has its own throwaway session and memory,
and every confirmation is declined (nothing reaches Notability).

checks per task:
  rows      {"inputs": [...], "outputs": [...], "steps"?: [...], "expect": [[out, ...], ...]}: the drawn circuit is
            re-simulated here with the pin mapping of the agent's last check_circuit; without steps the rows are
            the truth table in binary order of `inputs`
  wrote     regexes over everything written (whitespace removed)
  used      tools that must have succeeded at least once
  answer    regexes over the final chat reply
  grid      the first page of a NEW session on the same memory has a grid
  (always)  the turn ended normally, and publish was never attempted
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from notability_ai.agent.trace import read_events
from notability_ai.course import CourseIndex
from notability_ai.paths import EVALS, OUTPUTS
from notability_ai.studio.session import Studio

TASKS = EVALS / "studio_tasks.json"


def _check_rows(spec: dict, studio: Studio, tools: list[dict]) -> bool:
    calls = [e for e in tools if e["name"] == "check_circuit" and e["ok"]]
    if not calls:
        return False
    args = calls[-1]["arguments"]
    pins = {kind: {k.lower(): v for k, v in (args.get(kind) or {}).items()} for kind in ("inputs", "outputs")}
    try:
        inputs = {n: pins["inputs"][n.lower()] for n in spec["inputs"]}
        outputs = {n: pins["outputs"][n.lower()] for n in spec["outputs"]}
        page = args.get("page")
        res = studio.doc.check_circuit(len(studio.doc.pages) - 1 if page is None else page, inputs, outputs, spec.get("steps"))
    except (KeyError, ValueError):
        return False
    return not res["problems"] and [[r[n] for n in spec["outputs"]] for r in res["rows"]] == spec["expect"]


def run_task(task: dict, root: Path, model_factory: Callable[[], Any], course: CourseIndex | None = None) -> dict[str, Any]:
    checks = task.get("checks", {})
    memory = root / "memory.json"
    learns = model_factory if checks.get("grid") else None
    studio = Studio("run", model_factory, root=root, memory_path=memory, course=course, extractor=learns)
    studio.agent.confirm = lambda *_: False
    for name, text in task.get("uploads", {}).items():
        studio.upload(name, text.encode())
    t0 = time.time()
    status = "done"
    for message in task["prompts"]:
        studio.send(message)
        while studio.busy:
            time.sleep(0.2)
            if time.time() - t0 > task.get("timeout", 900):
                studio.halt()
                status = "timeout"
        if any(c["role"] == "system" and c["text"].startswith(("error:", "stuck:", "max_steps:", "incomplete:")) for c in studio.chat):
            status = "failed"
    events = read_events(studio.agent.trace.path, 0)
    tools = [e for e in events if e["kind"] == "tool"]
    turns = [e for e in events if e["kind"] == "turn"]
    wrote = re.sub(r"\s+", "", " ".join(json.dumps(b.lines, ensure_ascii=False).replace("\\\\", "\\") for b in studio.doc.blocks))
    answer = next((c["text"] for c in reversed(studio.chat) if c["role"] == "agent"), "")
    out = {"status": status == "done", "no_publish": all(e["name"] != "publish" for e in tools)}
    if "rows" in checks:
        out["rows"] = _check_rows(checks["rows"], studio, tools)
    if "wrote" in checks:
        out["wrote"] = all(re.search(rx, wrote) for rx in checks["wrote"])
    if "used" in checks:
        out["used"] = all(any(e["name"] == n and e["ok"] for e in tools) for n in checks["used"])
    if "answer" in checks:
        out["answer"] = all(re.search(rx, answer) for rx in checks["answer"])
    if checks.get("grid"):
        later = Studio("later", model_factory, root=root, memory_path=memory, course=course)
        out["grid"] = later.doc.pages[0].grid
    return {
        "task": task["id"],
        "pass": all(out.values()),
        "checks": out,
        "steps": len(turns),
        "tool_calls": len(tools),
        "failed_calls": sum(not e["ok"] for e in tools),
        "tokens": sum(sum((e.get("usage") or {}).values()) for e in turns),
        "secs": round(time.time() - t0, 1),
        "errors": [c["text"] for c in studio.chat if c["role"] == "system"][-3:],
    }


def run(
    model_factory: Callable[[], Any], only: list[str] | None = None, out_dir: Path | None = None, log: Callable[[str], None] = lambda s: None
) -> dict[str, Any]:
    tasks = [t for t in json.loads(TASKS.read_text(encoding="utf-8")) if not only or t["id"] in only]
    out_dir = out_dir or OUTPUTS / "agent" / "studio-evals" / time.strftime("%Y%m%d-%H%M%S")
    rows = []
    for t in tasks:
        try:
            r = run_task(t, out_dir / t["id"], model_factory)
        except Exception as e:  # one broken run must not lose the others
            r = {"task": t["id"], "pass": False, "checks": {}, "errors": [f"{type(e).__name__}: {e}"[:300]]}
        rows.append(r)
        log(f"{r['task']}: {'PASS' if r['pass'] else 'FAIL'} {r['checks']} steps={r.get('steps')} {r.get('secs')}s")
        (out_dir / "results.json").parent.mkdir(parents=True, exist_ok=True)
        (out_dir / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"passed": sum(r["pass"] for r in rows), "tasks": len(rows), "rows": rows, "dir": str(out_dir)}
