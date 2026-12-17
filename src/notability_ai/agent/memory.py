"""Long-term memory: what the agent has learned about this user, kept across sessions.

A small keyed store (JSON file, atomic writes). Each entry has a value, an optional note on where it came from,
and a timestamp. The whole store is rendered into the system prompt at session start (it is meant to stay small:
preferences, adaptation results, recurring corrections); the model edits it through the remember/forget tools.
Short-term memory is the conversation itself (loop.py); the full record of a run is its trace (trace.py).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

MAX_PROMPT_CHARS = 4000


class MemoryStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.entries: dict[str, dict[str, Any]] = self._read()

    def _read(self) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):  # keep the damaged file for inspection, start clean
            os.replace(self.path, self.path.with_suffix(f".corrupt-{int(time.time())}.json"))
            return {}

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        """Exclusive lock across processes; re-read inside so concurrent sessions merge instead of overwrite."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path.with_suffix(".lock"), "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            self.entries = self._read()
            yield
            tmp = self.path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(json.dumps(self.entries, ensure_ascii=False, indent=1, sort_keys=True))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)

    def remember(self, key: str, value: Any, source: str = "") -> dict[str, Any]:
        key = key.strip()
        if not key:
            raise ValueError("empty key")
        if key.startswith("plan.") and isinstance(value, str):  # code enforces these: "True" must mean True
            text = value.strip()
            if text.lower() in ("true", "false"):
                value = text.lower() == "true"
            elif text.replace(".", "", 1).isdigit():
                value = float(text)
        with self._locked():
            prev = self.entries.get(key, {}).get("value")
            self.entries[key] = {"value": value, "source": source, "updated": time.strftime("%Y-%m-%d %H:%M")}
        return {"key": key, "replaced": prev is not None, "previous": prev}

    def forget(self, key: str) -> dict[str, Any]:
        with self._locked():
            gone = self.entries.pop(key, None)
        return {"key": key, "removed": gone is not None}

    def get(self, key: str, default: Any | None = None) -> Any:
        e = self.entries.get(key)
        return e["value"] if e else default

    def items(self) -> list[dict[str, Any]]:
        """All entries as {key, value, source, updated}, sorted by key (for the studio memory panel)."""
        self.entries = self._read()
        return [{"key": k, **e} for k, e in sorted(self.entries.items())]

    def render(self) -> str:
        """Prompt block, stable ordering (keys sorted) so the prefix stays cache-friendly."""
        if not self.entries:
            return "(nothing remembered yet)"
        lines = [
            f"- {k}: {json.dumps(e['value'], ensure_ascii=False)}" + (f"  ({e['source']})" if e.get("source") else "") for k, e in sorted(self.entries.items())
        ]
        s = "\n".join(lines)
        return s if len(s) <= MAX_PROMPT_CHARS else s[:MAX_PROMPT_CHARS] + "\n- ... (truncated; forget stale keys)"
