"""Per-run step log (jsonl) + optional screenshots, for latency analysis and debugging."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from .geometry import Frame


class RunLog:
    def __init__(self, runs_dir: Path, task: str, save_shots: bool = True):
        self.dir = runs_dir / time.strftime("%Y%m%d-%H%M%S")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.save_shots = save_shots
        self._f = (self.dir / "steps.jsonl").open("a", encoding="utf-8")
        self._lock = threading.Lock()
        self.n = 0
        self.log({"event": "start", "task": task})

    def log(self, rec: dict) -> None:
        rec = {"t": round(time.time(), 3), **rec}
        with self._lock:
            self._f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            self._f.flush()

    def shot(self, frame: Frame | None, tag: str) -> str | None:
        if not (self.save_shots and frame is not None):
            return None
        self.n += 1
        name = f"{self.n:03d}_{tag}.jpg"
        data = frame.resized(1280).encode_jpeg(70)
        threading.Thread(target=(self.dir / name).write_bytes, args=(data,), daemon=True).start()
        return name

    def close(self) -> None:
        self.log({"event": "end"})
        self._f.close()
