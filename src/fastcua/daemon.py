"""Persistent local background daemon for sub-20ms CLI startup and warm OCR/Safety state.

Listens on ~/.fastcua/daemon.sock (Unix domain socket, mode 0600).
Keeps Python modules, Quartz/AppKit, Vision OCR models, httpx keep-alive pools,
and Safety._last_inject hot in memory across CLI invocations.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path

from .agent import Agent
from .config import Config

IDLE_TIMEOUT_S = 1800  # auto-exit after 30 min idle


def src_mtime() -> float:
    root = Path(__file__).resolve().parent
    return max((p.stat().st_mtime for p in root.glob("*.py")), default=0.0)


def sock_path(home: Path | None = None) -> Path:
    h = home or Path(os.environ.get("FASTCUA_HOME_DIR", str(Path.home() / ".fastcua")))
    return h / "daemon.sock"


def pid_path(home: Path | None = None) -> Path:
    return sock_path(home).with_suffix(".pid")


@contextlib.contextmanager
def _temp_env(overrides: dict[str, str]):
    if not overrides:
        yield
        return
    saved = {k: os.environ.get(k) for k in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for k, old in saved.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


def serve(home: Path | None = None) -> int:
    from . import cli

    sp = sock_path(home)
    pp = pid_path(home)
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.unlink(missing_ok=True)

    boot_mtime = src_mtime()
    agent = Agent(Config(), verbose=True, warmup=True)
    exec_lock = threading.Lock()
    stop_ev = threading.Event()
    last_req = [time.monotonic()]

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sp))
    os.chmod(sp, 0o600)
    srv.listen(8)
    srv.settimeout(1.0)
    pp.write_text(json.dumps({"pid": os.getpid(), "mtime": boot_mtime}))

    def _sig(*_):
        stop_ev.set()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    try:
        while not stop_ev.is_set():
            if time.monotonic() - last_req[0] > IDLE_TIMEOUT_S:
                break
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            last_req[0] = time.monotonic()
            with conn:
                try:
                    raw = b""
                    while not raw.endswith(b"\n"):
                        chunk = conn.recv(65536)
                        if not chunk:
                            break
                        raw += chunk
                    if not raw:
                        continue
                    req = json.loads(raw.decode())
                except Exception as e:
                    conn.sendall((json.dumps({"code": 1, "out": f"bad request: {e}"}) + "\n").encode())
                    continue

                op = req.get("op", "cli")
                if op == "ping":
                    conn.sendall((json.dumps({"ok": True, "pid": os.getpid(), "mtime": boot_mtime}) + "\n").encode())
                    continue
                if op == "stop":
                    conn.sendall((json.dumps({"ok": True}) + "\n").encode())
                    stop_ev.set()
                    continue

                argv = req.get("argv") or []
                env = req.get("env") or {}
                cwd = req.get("cwd")
                buf = io.StringIO()
                rc = 0
                with exec_lock:
                    try:
                        if cwd and os.path.isdir(cwd):
                            os.chdir(cwd)
                        with _temp_env(env):
                            cfg = Config()
                            agent.configure(cfg)
                            agent.perc = None  # fresh window perception at start of each RPC call
                            agent.log = None   # never leak a closed RunLog across RPC calls
                            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                                rc = cli.dispatch(argv, cfg, agent=agent)
                    except SystemExit as e:
                        rc = int(e.code) if isinstance(e.code, int) else (1 if e.code else 0)
                    except Exception as e:
                        buf.write(f"daemon error: {e}\n")
                        rc = 1
                resp = json.dumps({"code": rc, "out": buf.getvalue()}, ensure_ascii=False) + "\n"
                conn.sendall(resp.encode())
    finally:
        srv.close()
        sp.unlink(missing_ok=True)
        pp.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(serve())
