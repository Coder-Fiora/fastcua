"""Per-run step log (jsonl) + optional screenshots, for latency analysis and debugging."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from .geometry import Frame


class RunLog:
    def __init__(self, runs_dir: Path, task: str, save_shots: bool = True):
        now = time.time()
        base = f"{time.strftime('%Y%m%d-%H%M%S', time.localtime(now))}-{int((now % 1) * 1000):03d}"
        runs_dir.mkdir(parents=True, exist_ok=True)
        seq = 0
        while True:
            d = runs_dir / (base if seq == 0 else f"{base}-{seq}")
            try:
                d.mkdir(exist_ok=False)
                break
            except FileExistsError:
                seq += 1
        self.dir = d
        self.save_shots = save_shots
        self._f = (self.dir / "steps.jsonl").open("a", encoding="utf-8")
        self._lock = threading.Lock()
        self._writers: list[threading.Thread] = []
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
        path = self.dir / f"{self.n:03d}_{tag}.jpg"
        def _write():
            try:
                path.write_bytes(frame.resized(1280).encode_jpeg(70))
            except Exception:
                pass
        t = threading.Thread(target=_write, daemon=True)
        t.start()
        self._writers.append(t)
        return path.name

    def close(self) -> None:
        for t in self._writers:
            t.join(timeout=2.0)
        self._writers.clear()
        self.log({"event": "end"})
        self._f.close()
