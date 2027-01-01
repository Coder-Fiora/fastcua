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
MAX_RPC_BYTES = 8 * 1024 * 1024


def src_mtime() -> float:
    root = Path(__file__).resolve().parent
    return max((p.stat().st_mtime for p in root.glob("*.py")), default=0.0)


def sock_path(home: Path | None = None) -> Path:
    h = home or Path(os.environ.get("FASTCUA_HOME_DIR", str(Path.home() / ".fastcua")))
    return h / "daemon.sock"


def pid_path(home: Path | None = None) -> Path:
    return sock_path(home).with_suffix(".pid")


def active_session_path(home: Path | None = None) -> Path:
    return sock_path(home).with_name("active_session.json")


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _mark_active_session_disconnected(
    marker: Path,
    *,
    my_pid: int,
    reason: str,
    session_id: str | None = None,
    backend: str | None = None,
    failed_start: bool = False,
) -> None:
    existing: dict | None = None
    try:
        if marker.exists():
            raw = json.loads(marker.read_text("utf-8"))
            if isinstance(raw, dict):
                existing = raw
    except Exception:
        existing = None
    if existing is None and not session_id and not failed_start:
        return
    if existing is not None and existing.get("daemon_pid") not in (None, my_pid) and not session_id:
        return
    payload = {
        "state": "disconnected",
        "session_id": session_id or (existing or {}).get("session_id") or "",
        "backend": backend or (existing or {}).get("backend") or "",
        "daemon_pid": my_pid,
        "reason": reason,
    }
    try:
        _write_json_atomic(marker, payload)
    except OSError:
        pass


def _sync_active_session_marker(
    marker: Path,
    agent: Agent,
    *,
    my_pid: int,
    allow_unlink: bool = False,
    disconnect_reason: str | None = None,
) -> None:
    sess = agent.bg_session
    if sess is not None and sess.is_alive() and not sess.stopped_by_user:
        payload = {
            "state": "active",
            "session_id": sess.session_id,
            "backend": sess.backend,
            "daemon_pid": my_pid,
        }
        try:
            _write_json_atomic(marker, payload)
        except OSError:
            pass
    elif allow_unlink and not agent.target_lost:
        try:
            marker.unlink(missing_ok=True)
        except OSError:
            pass
    else:
        _mark_active_session_disconnected(
            marker,
            my_pid=my_pid,
            reason=disconnect_reason or "background session disconnected",
            session_id=getattr(sess, "session_id", None),
            backend=getattr(sess, "backend", None),
            failed_start=agent.target_lost,
        )


def _cleanup_daemon_files(
    sp: Path,
    pp: Path,
    *,
    my_pid: int,
    my_sock_ino: int,
    marker: Path | None = None,
    disconnect_reason: str | None = None,
) -> None:
    try:
        if sp.exists() and sp.stat().st_ino == my_sock_ino:
            sp.unlink(missing_ok=True)
    except OSError:
        pass
    try:
        if pp.exists():
            data = json.loads(pp.read_text("utf-8"))
            if isinstance(data, dict) and data.get("pid") == my_pid:
                pp.unlink(missing_ok=True)
    except Exception:
        pass
    if marker is not None and disconnect_reason:
        _mark_active_session_disconnected(marker, my_pid=my_pid, reason=disconnect_reason)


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


def _validated_rpc_fields(req: dict) -> tuple[str, list[str], dict[str, str], str | None, float | None]:
    """Validate untrusted RPC fields before dispatching into the CLI thread."""
    op = req.get("op", "cli")
    if not isinstance(op, str):
        raise ValueError("bad request: op must be a string")

    argv = req.get("argv", [])
    if argv is None:
        argv = []
    if not isinstance(argv, list) or any(not isinstance(arg, str) for arg in argv):
        raise ValueError("bad request: argv must be a list of strings")

    env = req.get("env", {})
    if env is None:
        env = {}
    if not isinstance(env, dict) or any(
        not isinstance(key, str) or not isinstance(value, str)
        for key, value in env.items()
    ):
        raise ValueError("bad request: env must be a string mapping")

    cwd = req.get("cwd")
    if cwd is not None and not isinstance(cwd, str):
        raise ValueError("bad request: cwd must be a string")

    want_mtime = req.get("mtime")
    if want_mtime is not None:
        try:
            want_mtime = float(want_mtime)
        except (TypeError, ValueError):
            raise ValueError("bad request: mtime must be numeric") from None
    return op, argv, env, cwd, want_mtime


def serve(home: Path | None = None) -> int:
    from . import cli

    sp = sock_path(home)
    pp = pid_path(home)
    marker = active_session_path(home)
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.unlink(missing_ok=True)

    boot_mtime = src_mtime()
    agent = Agent(Config(), verbose=True, warmup=True)
    # A fresh daemon cannot inherit a previous process's background target.
    agent.target_lost = marker.exists()
    exec_lock = threading.Lock()
    marker_lock = threading.Lock()
    agent._exec_lock = exec_lock
    stop_ev = threading.Event()
    shutdown_reason = ["daemon_exited"]
    last_req = [time.monotonic()]

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sp))
    os.chmod(sp, 0o600)
    srv.listen(32)
    srv.settimeout(0.15)
    my_sock_ino = sp.stat().st_ino
    my_pid = os.getpid()
    pp.write_text(json.dumps({"pid": my_pid, "mtime": boot_mtime, "ino": my_sock_ino}))
    try:
        os.chmod(pp, 0o600)
    except OSError:
        pass

    def _sig(*_):
        shutdown_reason[0] = "daemon_signal"
        stop_ev.set()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    def _sync_marker(*, allow_unlink: bool = False) -> None:
        # Serialize publication with the immediate unlink in the stop handler.
        with marker_lock:
            if not agent.session_stop_pending:
                _sync_active_session_marker(marker, agent, my_pid=my_pid, allow_unlink=allow_unlink)

    def _stop_session(*, from_hud: bool = False) -> bool:
        # An idle HUD close has no outstanding RPC to publish its state.
        # Retire the binding immediately, just like an explicit session stop.
        with marker_lock:
            if from_hud:
                current = agent.bg_session
                if current is None or not current.stopped_by_user:
                    return False  # A stale callback cannot cancel a replacement.
            closed = agent.request_session_stop()
            try:
                marker.unlink(missing_ok=True)
            except OSError as exc:
                unlink_error = exc
            else:
                unlink_error = None
        # Never wait here: the running RPC can itself be closing the HUD.
        if exec_lock.acquire(blocking=False):
            try:
                agent.finish_session_stop()
            finally:
                exec_lock.release()
        if unlink_error:
            raise unlink_error
        return closed

    agent._hud_stop_handler = lambda: _stop_session(from_hud=True)

    def _handle_conn(conn) -> None:
        with conn:
            try:
                raw = b""
                while not raw.endswith(b"\n"):
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    raw += chunk
                    if len(raw) > MAX_RPC_BYTES:
                        _safe_send(conn, {"code": 1, "out": "bad request: payload too large\n"})
                        return
                if not raw:
                    return
                req = json.loads(raw.decode())
                if not isinstance(req, dict):
                    _safe_send(conn, {"code": 1, "out": "bad request: expected JSON object"})
                    return
            except Exception as e:
                _safe_send(conn, {"code": 1, "out": f"bad request: {e}"})
                return

            try:
                op, argv, env, cwd, want_mtime = _validated_rpc_fields(req)
            except ValueError as exc:
                _safe_send(conn, {"code": 1, "out": f"{exc}\n"})
                return
            if op == "ping":
                _safe_send(conn, {"ok": True, "pid": os.getpid(), "mtime": boot_mtime})
                return
            if op == "stop":
                shutdown_reason[0] = "daemon_stopped"
                _safe_send(conn, {"ok": True})
                stop_ev.set()
                return

            if want_mtime is not None and abs(want_mtime - boot_mtime) >= 1e-3:
                shutdown_reason[0] = "daemon_stale_restart"
                _safe_send(conn, {"stale": True})
                stop_ev.set()
                return

            epoch = agent.safety.stop_epoch
            pos = [a for a in argv if not a.startswith("-")]
            if len(pos) >= 2 and pos[0] == "session" and pos[1] in ("status", "takeover", "resume", "stop", "wait-resume"):
                sub = pos[1]
                sess = agent.bg_session
                if sub == "status":
                    info = agent.session_status()
                    _safe_send(conn, {"code": 0, "out": json.dumps(info, ensure_ascii=False, indent=2) + "\n"})
                    return
                if sub == "takeover":
                    if not agent.in_background or sess is None:
                        _safe_send(conn, {"code": 1, "out": "■ no active background session to take over\n"})
                        return
                    sess.takeover()
                    _safe_send(conn, {"code": 0, "out": json.dumps(sess.info_dict(), ensure_ascii=False, indent=2) + "\n"})
                    return
                if sub == "resume":
                    if not agent.in_background or sess is None:
                        _safe_send(conn, {"code": 1, "out": "■ no active background session to resume\n"})
                        return
                    try:
                        resumed = sess.resume()
                    except Exception as exc:
                        _safe_send(conn, {"code": 1, "out": f"■ resume failed ({type(exc).__name__}); session remains paused\n"})
                        return
                    if not resumed:
                        _safe_send(conn, {"code": 1, "out": "■ resume cancelled or no longer paused\n"})
                        return
                    _safe_send(conn, {"code": 0, "out": json.dumps(sess.info_dict(), ensure_ascii=False, indent=2) + "\n"})
                    return
                if sub == "wait-resume":
                    if not agent.in_background or sess is None:
                        _safe_send(conn, {"code": 1, "out": "■ no active background session\n"})
                        return
                    try:
                        parsed = cli._build_parser().parse_args(argv)
                    except SystemExit as e:
                        rc_p = int(e.code) if isinstance(e.code, int) else 1
                        _safe_send(conn, {"code": rc_p, "out": "■ invalid wait-resume arguments\n"})
                        return
                    outcome = sess.wait_for_resume_event(timeout_s=getattr(parsed, "timeout", None))
                    if outcome == "stopped":
                        _safe_send(conn, {"code": 0, "out": "[SESSION_STOPPED] Background session stopped.\n"})
                        return
                    if outcome == "replaced":
                        _safe_send(conn, {"code": 0, "out": "[WAIT_REPLACED] Replaced by a newer wait-resume listener.\n"})
                        return
                    if outcome == "timeout":
                        _safe_send(conn, {"code": 1, "out": "[WAIT_TIMEOUT] Timed out waiting for user resume.\n"})
                        return
                    buf_w = io.StringIO()
                    rc_w = 0
                    stopped_now = False
                    with exec_lock:
                        if agent.bg_session is not sess or not sess.is_alive() or sess.stopped_by_user:
                            stopped_now = True
                        else:
                            try:
                                with _temp_env(env):
                                    cfg_w = Config()
                                    agent.configure(cfg_w)
                                    sess.consume_user_intervened()
                                    agent.perc = None
                                    if not getattr(parsed, "no_observe", False):
                                        with contextlib.redirect_stdout(buf_w), contextlib.redirect_stderr(buf_w):
                                            cli._print_observation(
                                                cfg_w,
                                                p=None,
                                                ocr_mode=cli._ocr_mode(parsed),
                                                som=getattr(parsed, "som", False),
                                                som_all=getattr(parsed, "som_all", False),
                                                shot=cli._shot_flag(parsed),
                                                from_act=False,
                                                diff_mode=getattr(parsed, "diff", False),
                                                agent=agent,
                                            )
                            except Exception as e:
                                buf_w.write(f"wait-resume error: {e}\n")
                                rc_w = 1
                        _sync_marker()
                    if stopped_now:
                        _safe_send(conn, {"code": 0, "out": "[SESSION_STOPPED] Background session stopped.\n"})
                        return
                    if rc_w == 0:
                        buf_w.write(
                            "⏸▶ [USER_TAKEOVER_RESUMED] User clicked '继续自动' in the PiP preview HUD. "
                            "Inspect the updated screen above, determine what the user did, and immediately "
                            "continue executing the next step without asking the user to type '继续'.\n"
                        )
                    _safe_send(conn, {"code": rc_w, "out": buf_w.getvalue()})
                    return
                if sub == "stop":
                    try:
                        closed = _stop_session()
                    except OSError as exc:
                        _safe_send(conn, {"code": 1, "out": f"■ failed to clear session marker: {exc}\n"})
                        return
                    _safe_send(conn, {"code": 0, "out": "session stopped\n" if closed else "no active background session\n"})
                    return

            expected_sid = req.get("expected_session_id")
            buf = io.StringIO()
            rc = 0
            explicit_close = (
                "--close-session" in argv
                or (len(pos) >= 2 and pos[0] == "session" and pos[1] == "stop")
                or (
                    len(pos) >= 2
                    and pos[0] == "session"
                    and pos[1] == "start"
                    and any(
                        argv[i] == "--backend" and i + 1 < len(argv) and argv[i + 1] == "desktop"
                        for i in range(len(argv))
                    )
                )
            )
            with exec_lock:
                # `os.chdir` is process-global. Restore it after each RPC so a
                # request from one client cannot change later daemon requests.
                cwd_before = os.getcwd()
                try:
                    agent.finish_session_stop()
                    if epoch != agent.safety.stop_epoch:
                        _safe_send(conn, {"code": 1, "out": "■ request cancelled by session stop\n"})
                        return
                    if expected_sid:
                        cur_sess = agent.bg_session
                        if cur_sess is None or cur_sess.session_id != expected_sid or not cur_sess.is_alive():
                            # A late client is not authoritative about the current target.
                            # Only publish a disconnect for an actual lost session.
                            if cur_sess is not None and cur_sess.session_id == expected_sid:
                                _sync_marker()
                            _safe_send(conn, {
                                "code": 1,
                                "out": "■ background session lost or daemon restarted; refusing desktop fallback\n",
                            })
                            return
                    try:
                        if cwd and os.path.isdir(cwd):
                            os.chdir(cwd)
                        with agent.safety.request(epoch), _temp_env(env):
                            cfg = Config()
                            owner = req.get("preview_owner_pid")
                            cfg.preview_owner_pid = owner if type(owner) is int and 1 < owner < 2**31 else 0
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
                    finally:
                        if agent.finish_session_stop():
                            rc = 1
                            buf.write("■ request cancelled by session stop\n")
                            explicit_close = True
                        stopped_by_user = bool(agent.bg_session is not None and agent.bg_session.stopped_by_user)
                        if stopped_by_user:
                            agent.close_session()
                        _sync_marker(allow_unlink=explicit_close or stopped_by_user)
                finally:
                    try:
                        os.chdir(cwd_before)
                    except OSError:
                        pass
            _safe_send(conn, {"code": rc, "out": buf.getvalue()})

    try:
        while not stop_ev.is_set():
            if time.monotonic() - last_req[0] > IDLE_TIMEOUT_S:
                shutdown_reason[0] = "daemon_idle_timeout"
                break
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                shutdown_reason[0] = "daemon_socket_error"
                break
            last_req[0] = time.monotonic()
            threading.Thread(target=_handle_conn, args=(conn,), daemon=True).start()
    finally:
        had_live_sess = agent.bg_session is not None and not agent.session_stop_pending
        sess_sid = getattr(agent.bg_session, "session_id", None)
        sess_be = getattr(agent.bg_session, "backend", None)
        try:
            agent.safety.kill()
            agent.close_session(reset_safety=False)
        except Exception:
            pass
        if had_live_sess:
            _mark_active_session_disconnected(
                marker,
                my_pid=my_pid,
                reason=shutdown_reason[0],
                session_id=sess_sid,
                backend=sess_be,
            )
        try:
            from .capture import stop_sck
            stop_sck()
        except Exception:
            pass
        srv.close()
        _cleanup_daemon_files(
            sp,
            pp,
            my_pid=my_pid,
            my_sock_ino=my_sock_ino,
            marker=marker,
            disconnect_reason=shutdown_reason[0],
        )
    return 0


if __name__ == "__main__":
    sys.exit(serve())
