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
    managed = ({k for k in os.environ if k.startswith(("FASTCUA_", "OPENAI_")) and k != "FASTCUA_HOME_DIR"} | set(overrides))
    saved = {k: os.environ.get(k) for k in managed}
    for k in managed:
        if k in overrides:
            os.environ[k] = overrides[k]
        else:
            os.environ.pop(k, None)
    try:
        yield
    finally:
        for k, old in saved.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


def _safe_send(conn, obj: dict) -> None:
    try:
        conn.sendall((json.dumps(obj, ensure_ascii=False) + "\n").encode())
    except (BrokenPipeError, ConnectionResetError, OSError):
        pass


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
    srv.listen(32)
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
                    if not isinstance(req, dict):
                        _safe_send(conn, {"code": 1, "out": "bad request: expected JSON object"})
                        continue
                except Exception as e:
                    _safe_send(conn, {"code": 1, "out": f"bad request: {e}"})
                    continue

                op = req.get("op", "cli")
                if op == "ping":
                    _safe_send(conn, {"ok": True, "pid": os.getpid(), "mtime": boot_mtime})
                    continue
                if op == "stop":
                    _safe_send(conn, {"ok": True})
                    stop_ev.set()
                    continue

                want_mtime = req.get("mtime")
                if want_mtime is not None and abs(float(want_mtime) - boot_mtime) >= 1e-3:
                    _safe_send(conn, {"stale": True})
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
                            # Reuse fresh Perception across observe -> act/locate within TTL on same window
                            cmd_name = next((a for a in argv if not a.startswith("-")), "")
                            if cmd_name in ("act", "locate"):
                                agent.try_reuse_perc(cfg.daemon_perc_ttl_s)
                            else:
                                agent.perc = None
                            agent.log = None   # never leak a closed RunLog across RPC calls
                            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                                rc = cli.dispatch(argv, cfg, agent=agent)
                    except SystemExit as e:
                        rc = int(e.code) if isinstance(e.code, int) else (1 if e.code else 0)
                    except Exception as e:
                        import traceback
                        buf.write(f"daemon error: {e}\n")
                        traceback.print_exc(file=sys.stderr)
                        rc = 1
                _safe_send(conn, {"code": rc, "out": buf.getvalue()})
    finally:
        try:
            from .capture import stop_sck
            stop_sck()
        except Exception:
            pass
        srv.close()
        sp.unlink(missing_ok=True)
        pp.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(serve())
