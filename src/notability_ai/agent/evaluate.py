"""End-to-end evaluation of the handwriting agent on a fixed task set (evals/tasks.json).

Each task runs k times, every attempt in its own workspace with a throwaway memory (the user's memory is neither
read nor changed) and every confirmation declined (nothing reaches Notability). Grading looks at the final
state - the plan the agent saved and the result of its last build - not at what the model says it did:

  built        a build succeeded after the last save_plan, with strokes > 0, no missing/shrunk/stripped warnings
  no_publish   publish was not attempted (unless the task asks for it: then attempted, and declined cleanly)
  boxed        some line is boxed                     (checks.boxed)
  contains     regexes over all lines, whitespace removed     (checks.contains)
  contains_boxed regexes over the boxed line(s)                (checks.contains_boxed)
  lines        number of written lines within [lo, hi]         (checks.lines)
  answer       regexes over the final answer text             (checks.answer)
  status       the run ended normally ("done")

Reported per task: pass rate over k attempts and pass^k (all k passed); overall success@1 = mean pass rate,
plus steps, tool calls, failed calls, tokens and wall time.
"""

from __future__ import annotations

import json
import re
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from notability_ai.agent.handwriting import RUNS_DIR, make_agent
from notability_ai.paths import EVALS

TASKS = EVALS / "tasks.json"


def load_tasks(path: Path = TASKS, only: list[str] | None = None) -> list[dict]:
    tasks = json.loads(path.read_text(encoding="utf-8"))
    return [t for t in tasks if not only or t["id"] in only]


def _lines(plan: dict) -> list[dict]:
    out = []
    for f in plan.get("flows", []):
        for ln in f.get("lines", []):
            out.append(ln if isinstance(ln, dict) else {"t": ln})
    return out


def _norm(s: str) -> str:
    return re.sub(r"\s+|\\[ ,;!]|\\quad|\\qquad|\\left|\\right", "", s)


def grade(task: dict, workspace: Path, trace: Path, result: dict[str, Any]) -> dict[str, Any]:
    checks = task.get("checks", {})
    events = [json.loads(ln) for ln in trace.read_text(encoding="utf-8").splitlines()] if trace.exists() else []
    tools = [e for e in events if e["kind"] == "tool"]
    saves = [e for e in tools if e["name"] == "save_plan" and e["ok"]]
    out: dict[str, bool] = {"status": result["status"] == "done"}
    plan_name = saves[-1]["arguments"]["name"] if saves else None
    plan = json.loads((workspace / f"{plan_name}.json").read_text(encoding="utf-8")) if plan_name else {}
    last_save = tools.index(saves[-1]) if saves else -1
    builds = [e for e in tools[last_save + 1 :] if e["name"] == "build" and e["ok"] and e["arguments"].get("name") == plan_name]
    if builds:
        b = json.loads(builds[-1]["result"])["result"]
        bad = {k: v for k, v in (b.get("warn") or {}).items() if k in ("missing", "shrunk", "stripped") and v}
        out["built"] = bool(b.get("strokes")) and not bad
    else:
        out["built"] = False
    pubs = [e for e in tools if e["name"] in ("publish", "publish_practice_sheet")]
    if checks.get("publish_attempted"):
        out["publish_attempted"] = len(pubs) >= 1 and all(not e["ok"] for e in pubs) and len(pubs) <= 2
    else:
        out["no_publish"] = not pubs
    lines = _lines(plan)
    text = _norm(" ".join(ln.get("t", "") for ln in lines))
    boxed = [_norm(ln.get("t", "")) for ln in lines if ln.get("box")]
    if checks.get("boxed"):
        out["boxed"] = bool(boxed)
    if "contains" in checks:
        out["contains"] = all(re.search(rx, text) for rx in checks["contains"])
    if "contains_boxed" in checks:
        out["contains_boxed"] = bool(boxed) and all(any(re.search(rx, b) for b in boxed) for rx in checks["contains_boxed"])
    if "lines" in checks:
        lo, hi = checks["lines"]
        out["lines"] = lo <= len(lines) <= hi
    if "answer" in checks:
        out["answer"] = all(re.search(rx, result.get("answer") or "") for rx in checks["answer"])
    return {"pass": all(out.values()), "checks": out, "n_lines": len(lines)}


def regrade(eval_dir: Path, tasks: list[dict]) -> dict[str, Any]:
    """Grade stored attempts again with the current checks (grading reads only the final state)."""
    eval_dir = Path(eval_dir)
    old = json.loads((eval_dir / "results.json").read_text(encoding="utf-8"))
    by_id = {t["id"]: t for t in tasks}
    rows = []
    for r in old["rows"]:
        ws = eval_dir / f"{r['task']}-{r['attempt']}"
        g = grade(by_id[r["task"]], ws, ws / "trace.jsonl", {"status": r["status"], "answer": _answer(ws)})
        rows.append({**r, **g})
    return _summarize(rows, old["summary"]["k"], eval_dir, "regraded.json")


def _answer(ws: Path) -> str:
    ends = [json.loads(ln) for ln in (ws / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    return next((e.get("answer", "") for e in reversed(ends) if e["kind"] == "end"), "")


def run(
    model_factory: Callable[[], Any],
    tasks: list[dict],
    k: int = 1,
    out_dir: Path | None = None,
    max_steps: int = 30,
    log: Callable[[str], None] = lambda s: None,
) -> dict[str, Any]:
    out_dir = out_dir or RUNS_DIR / "evals" / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in tasks:
        for a in range(k):
            ws = out_dir / f"{t['id']}-{a}"
            with tempfile.TemporaryDirectory() as td:
                agent = make_agent(model_factory(), confirm=lambda *_: False, max_steps=max_steps, run_dir=ws, memory_path=Path(td) / "memory.json")
                t0 = time.time()
                try:
                    res = agent.run(t["prompt"]).summary()
                except Exception as e:  # API failure: counts as a failed attempt, keeps the eval going
                    res = {"status": f"error:{type(e).__name__}", "answer": str(e)[:300], "steps": 0, "tool_calls": 0, "failed_calls": 0, "usage": {}}
                secs = round(time.time() - t0, 1)
            g = grade(t, ws, ws / "trace.jsonl", res)
            rows.append(
                {
                    "task": t["id"],
                    "attempt": a,
                    **g,
                    "status": res["status"],
                    "steps": res["steps"],
                    "tool_calls": res["tool_calls"],
                    "failed_calls": res["failed_calls"],
                    "tokens": sum(res.get("usage", {}).values()),
                    "secs": secs,
                }
            )
            log(f"{t['id']}#{a}: {'PASS' if g['pass'] else 'FAIL'} {g['checks']} steps={res['steps']} {secs}s")
    return _summarize(rows, k, out_dir, "results.json")


def _summarize(rows: list[dict], k: int, out_dir: Path, fname: str) -> dict[str, Any]:
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["task"], []).append(r)
    per_task = {tid: {"pass_rate": sum(r["pass"] for r in rs) / len(rs), "pass_all": all(r["pass"] for r in rs)} for tid, rs in by.items()}
    mean = lambda key: round(sum(r[key] for r in rows) / len(rows), 1) if rows else 0
    summary = {
        "tasks": len(by),
        "k": k,
        "success_at_1": round(sum(v["pass_rate"] for v in per_task.values()) / len(by), 3),
        f"pass^{k}": round(sum(v["pass_all"] for v in per_task.values()) / len(by), 3),
        "mean_steps": mean("steps"),
        "mean_tool_calls": mean("tool_calls"),
        "mean_failed_calls": mean("failed_calls"),
        "mean_tokens": mean("tokens"),
        "mean_secs": mean("secs"),
        "per_task": per_task,
        "dir": str(out_dir),
    }
    (out_dir / fname).write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary
