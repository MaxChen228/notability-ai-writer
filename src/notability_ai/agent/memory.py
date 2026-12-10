"""Long-term memory: what the agent has learned about this user, kept across sessions.

A small keyed store (JSON file, atomic writes). Each entry has a value, an optional note on where it came from,
and a timestamp. The whole store is rendered into the system prompt at session start (it is meant to stay small:
preferences, adaptation results, recurring corrections); the model edits it through the remember/forget tools.
Short-term memory is the conversation itself (loop.py); the full record of a run is its trace (trace.py).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

MAX_PROMPT_CHARS = 4000


class MemoryStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.entries: Dict[str, Dict[str, Any]] = {}
        if self.path.exists():
            self.entries = json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.entries, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)

    def remember(self, key: str, value: Any, source: str = "") -> Dict[str, Any]:
        key = key.strip()
        if not key:
            raise ValueError("empty key")
        prev = self.entries.get(key, {}).get("value")
        self.entries[key] = {"value": value, "source": source, "updated": time.strftime("%Y-%m-%d %H:%M")}
        self._save()
        return {"key": key, "replaced": prev is not None, "previous": prev}

    def forget(self, key: str) -> Dict[str, Any]:
        gone = self.entries.pop(key, None)
        if gone is not None:
            self._save()
        return {"key": key, "removed": gone is not None}

    def get(self, key: str, default: Optional[Any] = None) -> Any:
        e = self.entries.get(key)
        return e["value"] if e else default

    def render(self) -> str:
        """Prompt block, stable ordering (keys sorted) so the prefix stays cache-friendly."""
        if not self.entries:
            return "(nothing remembered yet)"
        lines = [f"- {k}: {json.dumps(e['value'], ensure_ascii=False)}" + (f"  ({e['source']})" if e.get("source") else "")
                 for k, e in sorted(self.entries.items())]
        s = "\n".join(lines)
        return s if len(s) <= MAX_PROMPT_CHARS else s[:MAX_PROMPT_CHARS] + "\n- ... (truncated; forget stale keys)"
