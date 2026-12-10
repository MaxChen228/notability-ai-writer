"""Run trace: one JSONL event per model turn / tool call, for replay, debugging and evaluation."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional


class Trace:
    def __init__(self, path: Optional[Path]):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def event(self, kind: str, **data: Any) -> None:
        if not self.path:
            return
        rec = {"t": round(time.time(), 3), "kind": kind, **data}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
