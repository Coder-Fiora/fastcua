"""fastcua CLI: doctor | observe | act | locate | run | replay | skills | daemon.

Top-level keeps stdlib-only imports so thin-client calls via the daemon start in ~15ms.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from . import __version__


def _home_dir() -> Path:
    return Path(os.environ.get("FASTCUA_HOME_DIR", str(Path.home() / ".fastcua")))


def _sock_path() -> Path:
    return _home_dir() / "daemon.sock"


def _pid_path() -> Path:
    return _sock_path().with_suffix(".pid")


def _active_session_path() -> Path:
    return _sock_path().with_name("active_session.json")


def _read_active_session_marker() -> dict | None:
    mp = _active_session_path()
    if not mp.exists():
        return None
    try:
        data = json.loads(mp.read_text("utf-8"))
    except Exception as e:
        return {"state": "disconnected", "corrupted": True, "reason": f"corrupted marker: {e}"}
    if not isinstance(data, dict):
        return {"state": "disconnected", "corrupted": True, "reason": "invalid marker format"}
    if data.get("state") == "disconnected":
        return {**data, "state": "disconnected"}
    if data.get("session_id"):
        return {**data, "state": "active"}
    return {"state": "disconnected", "corrupted": True, "reason": "missing session_id in marker"}


def _pid_alive(pid: int | None) -> bool:
    if not pid or int(pid) <= 0:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _read_daemon_pid() -> int | None:
    pp = _pid_path()
    try:
        if pp.exists():
            data = json.loads(pp.read_text("utf-8"))
            pid = int(data.get("pid") or 0)
            return pid if pid > 0 else None
    except Exception:
        pass
    return None


def _src_mtime() -> float:
    root = Path(__file__).resolve().parent
    return max((p.stat().st_mtime for p in root.glob("*.py")), default=0.0)


def _rpc(op: str, payload: dict | None = None, timeout: float | None = 120.0) -> dict:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect(str(_sock_path()))
    with s:
        msg = json.dumps({"op": op, **(payload or {})}, ensure_ascii=False) + "\n"
        s.sendall(msg.encode())
        chunks = []
        while True:
            b = s.recv(65536)
            if not b:
                break
            chunks.append(b)
            if b.endswith(b"\n"):
                break
        return json.loads(b"".join(chunks).decode())


def _stop_existing_daemon(timeout_s: float = 3.0) -> bool:
    sp = _sock_path()
    pp = _pid_path()
    old_pid = _read_daemon_pid()
    had_any = sp.exists() or (old_pid is not None and _pid_alive(old_pid))
    if not had_any:
        if pp.exists():
            pp.unlink(missing_ok=True)
        return False
    if sp.exists():
        if old_pid is None:
            try:
                pong = _rpc("ping", timeout=0.4)
                if pong.get("pid"):
                    old_pid = int(pong["pid"])
            except Exception:
                pass
        try:
            _rpc("stop", timeout=1.0)
        except Exception:
            pass
    if old_pid is not None and _pid_alive(old_pid):
        deadline = time.monotonic() + max(0.2, float(timeout_s))
        while time.monotonic() < deadline:
            if not _pid_alive(old_pid):
                break
            time.sleep(0.05)
        if _pid_alive(old_pid):
            try:
                os.kill(int(old_pid), signal.SIGTERM)
            except Exception:
                pass
            deadline2 = time.monotonic() + 1.0
            while time.monotonic() < deadline2:
                if not _pid_alive(old_pid):
                    break
                time.sleep(0.05)
    else:
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline and sp.exists():
            time.sleep(0.04)
    sp.unlink(missing_ok=True)
    if pp.exists():
        cur_pid = _read_daemon_pid()
        if cur_pid is None or cur_pid == old_pid or not _pid_alive(cur_pid):
            pp.unlink(missing_ok=True)
    return True


def _spawn_daemon(*, exclude_pid: int | None = None) -> bool:
    sp = _sock_path()
    log_path = _home_dir() / "daemon.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as lf:
        subprocess.Popen(
            [sys.executable, "-m", "fastcua.daemon"],
            stdin=subprocess.DEVNULL, stdout=lf, stderr=lf, start_new_session=True,
        )
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if sp.exists():
            try:
                pong = _rpc("ping", timeout=0.3)
                if pong.get("ok") and (exclude_pid is None or pong.get("pid") != exclude_pid):
                    return True
            except Exception:
                pass
        time.sleep(0.02)
    return False


def _ensure_daemon(*, check_fresh: bool = False) -> bool:
    sp = _sock_path()
    exclude_pid: int | None = None
    if sp.exists():
        if not check_fresh:
            return True  # Skip extra ping round-trip; `cli` RPC validates mtime inline
        want_mtime = _src_mtime()
        try:
            pong = _rpc("ping", timeout=0.5)
            if pong.get("ok") and abs(float(pong.get("mtime", 0)) - want_mtime) < 1e-3:
                return True
            exclude_pid = int(pong.get("pid")) if pong.get("pid") else None
        except Exception:
            pass
        _stop_existing_daemon()
    elif _read_daemon_pid() is not None:
        old_pid = _read_daemon_pid()
        if _pid_alive(old_pid):
            exclude_pid = old_pid
            _stop_existing_daemon()
        else:
            _pid_path().unlink(missing_ok=True)
    return _spawn_daemon(exclude_pid=exclude_pid)


# ------------------------------------------------------------------ heavy commands (lazy imports)

def _bench(fn, n=10, *, max_total_s: float = 8.0):
    import statistics
    ts = []
    out = None
    t_start = time.monotonic()
    for i in range(n):
        t = time.monotonic()
        out = fn()
        ts.append((time.monotonic() - t) * 1000)
        if i >= 0 and (time.monotonic() - t_start) >= max_total_s:
            break
    return statistics.median(ts), out


def _load_steps(spec: str):
    from .plan import Step
    raw = sys.stdin.read() if spec == "-" else (Path(spec[1:]).read_text() if spec.startswith("@") else spec)
    data = json.loads(raw)
    if isinstance(data, dict):
        data = data.get("steps", [data]) if "steps" in data and "action" not in data else [data]
    if not isinstance(data, list):
        raise ValueError("steps JSON must be an object or list of step objects")
    return [Step.from_dict(d) for d in data]


def _parse_params(raw_list: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for kv in raw_list or ():
        if "=" not in kv:
            raise ValueError(f"invalid --param {kv!r} (expected name=value)")
        k, v = kv.split("=", 1)
        out[k] = v
    return out


def _format_diff_lines(prev: list[str] | None, cur: list[str]) -> tuple[str, bool]:
    """Return (formatted_text, is_diff). Shows only +added / -removed lines when prev exists."""
    if prev is None:
        return "\n".join(cur), False
    prev_set = set(prev)
    cur_set = set(cur)
    added = [ln for ln in cur if ln not in prev_set]
    removed = [ln for ln in prev if ln not in cur_set]
    if not added and not removed:
        return "  (unchanged)", True
    out = [f"+ {ln}" for ln in added] + [f"- {ln}" for ln in removed[:30]]
    return "\n".join(out), True


def _print_observation(cfg, *, p=None, full: bool = False, ocr_mode: str = "auto",
                       out_path: Path | None = None, som: bool = False,
                       som_all: bool = False,
                       roi: str | None = None, shot: bool | None = None,
                       from_act: bool = False, act_ok: bool = True,
                       diff_mode: bool = False, agent=None) -> None:
    from . import ax, ocr, vlm
    from .capture import capture, frontmost_window
    from .geometry import parse_roi
    from .grounding import Perception

    use_som = som or som_all
    need_eager_shot = (
        False if shot is False
        else True if (shot is True or use_som or roi is not None or out_path is not None or not from_act)
        else (not act_ok or not cfg.lazy_screenshots)
    )
    bg_sess = agent._require_live_bg_session() if agent is not None else None
    if p is None:
        if bg_sess is not None:
            from .session import WindowImageUnavailable
            try:
                p = agent.observe(
                    fresh=True,
                    ax_on=True,
                    ocr_on=(ocr_mode == "always" and not roi),
                    ocr_accurate=(ocr_mode != "fast"),
                )
            except WindowImageUnavailable as exc:
                agent.perc = None
                agent._last_obs_lines = None
                (cfg.home / "tmp" / "observe.jpg").unlink(missing_ok=True)
                if (bg_sess.backend != "pid" or from_act or shot or out_path or roi or use_som
                        or ocr_mode in ("always", "fast")):
                    raise
                nodes = bg_sess.ax_nodes()
                if not nodes or not bg_sess.is_alive():
                    raise
                summary = ax.summarize(nodes, limit=80)
                if not summary.strip():
                    raise
                print(f"app: {bg_sess.app} (pid={bg_sess.backend_obj.pid}) | read-only AX")
                print(f"screenshot: skipped ({exc}). Restore the full window and observe again before input.")
                print(f"ax ({len(nodes)} total):\n{summary}")
                return
        else:
            if full:
                _, info = frontmost_window()
                frame = capture()
                cap_f = True
            else:
                frame, info = None, None
                cap_f = need_eager_shot or ocr_mode in ("always", "fast") or not ax.is_trusted()
            p = Perception(cfg, frame=frame, info=info, capture_frame=cap_f).prefetch(
                ax_on=True, ocr_on=(ocr_mode == "always" and not roi))
            if ocr_mode == "fast" and not roi:
                p.ocr_future(accurate=False)
    elif (ocr_mode in ("always", "fast")) and not roi:
        p.ocr_future(accurate=(ocr_mode != "fast"))

    if agent is not None:
        agent.perc = p
        if bg_sess is not None and p.has_frame:
            bg_sess.push_preview(p.frame, status=p.info.get("window_title") or "observe")

    nodes = p.ax_nodes() if (p.has_custom_ax or ax.is_trusted()) else []
    sr = p.screen_rect
    roi_rect = parse_roi(roi, sr) if roi else None
    view_rect = roi_rect or sr
    ax_txt = ax.summarize(nodes, limit=80, clip=view_rect)
    ax_lines = ax_txt.splitlines() if ax_txt else []

    all_som = p.som_nodes(include_labeled=som_all) if nodes else []
    if roi_rect is not None:
        som_pairs = [(i, n) for i, n in enumerate(all_som, 1) if n.rect and n.rect.intersect(roi_rect) is not None]
    else:
        som_pairs = list(enumerate(all_som, 1))

    shot_path = out_path or (cfg.home / "tmp" / "observe.jpg")
    want_shot = (
        False if shot is False
        else True if (shot is True or use_som or roi_rect is not None or out_path is not None or not from_act)
        else (not act_ok or not cfg.lazy_screenshots or len(ax_lines) < 6)
    )
    if want_shot:
        shot_path.parent.mkdir(parents=True, exist_ok=True)
        vis_frame = p.frame.crop_screen(roi_rect) if roi_rect is not None else p.frame
        vis_frame = vis_frame.resized(cfg.planner_max_side)
        if use_som and som_pairs:
            vis_frame = vlm.annotate_som(vis_frame, som_pairs)
        shot_path.write_bytes(vis_frame.encode_jpeg(80))
        shot_note = str(shot_path)
    else:
        if out_path is None:
            shot_path.unlink(missing_ok=True)
        shot_note = "skipped (--no-shot)" if shot is False else "skipped (ax ok; pass --shot to save)"

    prev_obs = getattr(agent, "_last_obs_lines", None) if (diff_mode and agent is not None) else None
    app_line = f"app: {p.info.get('app', '?')} ({p.info.get('bundle', '')}) | title: {p.info.get('window_title', '')!r}"
    if p.info.get("url"):
        app_line += f" | url: {p.info['url']}"
    print(app_line)
    print(f"rect: ({view_rect.x:.0f},{view_rect.y:.0f}) {view_rect.w:.0f}x{view_rect.h:.0f}pt | screenshot: {shot_note}")
    if getattr(cfg, "auto_script", True) and p.info.get("backend") not in ("cdp", "vm"):
        from . import scripting
        cap = scripting.probe_app_scriptability(p.info.get("app", ""), p.info.get("bundle", ""), p.info.get("pid"))
        sh = cap.format_for_planner()
        if sh:
            print(f"scriptable: {sh}")
    if diff_mode and prev_obs is not None:
        diff_txt, _ = _format_diff_lines(prev_obs.get("ax"), ax_lines)
        print(f"ax diff ({len(ax_lines)} shown / {len(nodes)} total):")
        print(diff_txt or "  (none)")
    else:
        print(f"ax ({len(ax_lines)} shown / {len(nodes)} total):")
        print(ax_txt or "  (none)")
    if som_pairs:
        print(f"unlabeled ({len(som_pairs)}, use som: N):")
        bw, bh = max(1.0, sr.w), max(1.0, sr.h)
        for i, n in som_pairs[:25]:
            rx = max(0.0, min(1.0, (n.rect.cx - sr.x) / bw))
            ry = max(0.0, min(1.0, (n.rect.cy - sr.y) / bh))
            print(f"  [#{i}] {n.role[2:]} @({rx:.3f},{ry:.3f}) {n.rect.w:.0f}x{n.rect.h:.0f}pt")

    run_ocr = ocr_mode in ("always", "fast") or (ocr_mode == "auto" and len(ax_lines) < 6)
    ocr_lines_str: list[str] = []
    if run_ocr:
        if roi_rect is not None:
            langs = cfg.ocr_languages if ocr_mode != "fast" else ("en-US",)
            lines = ocr.recognize(p.frame, langs, accurate=(ocr_mode != "fast"), roi=roi_rect)
        else:
            lines = p.ocr_lines(accurate=(ocr_mode != "fast"))
        ocr_lines_str = ocr.summarize(lines, limit=80).splitlines() if lines else []
        if diff_mode and prev_obs is not None and prev_obs.get("ocr") is not None:
            odiff, _ = _format_diff_lines(prev_obs.get("ocr"), ocr_lines_str)
            print(f"ocr diff ({len(lines)} lines):")
            print(odiff)
        else:
            print(f"ocr ({len(lines)} lines):")
            if ocr_lines_str:
                print("\n".join("  " + ln for ln in ocr_lines_str))
    if agent is not None:
        agent._last_obs_lines = {"ax": ax_lines, "ocr": ocr_lines_str if run_ocr else None}
    if bg_sess is not None and bg_sess.backend == "pid" and not from_act and p.has_frame:
        bg_sess.backend_obj.acknowledge_observation(p.info)
        if bg_sess.preview_requested and bg_sess.preview is None:
            bg_sess.ensure_preview(True, owner_pid=cfg.preview_owner_pid)
            bg_sess.push_preview(p.frame, status="observe")


def cmd_doctor(args, cfg, agent=None) -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    import Quartz
    from . import ax, ocr
    from .capture import capture, capture_active_window, frontmost_window, is_screen_locked, monitors

    print("== permissions ==", flush=True)
    from . import scripting
    sr = bool(Quartz.CGPreflightScreenCaptureAccess())
    tr = ax.is_trusted(prompt=args.prompt)
    auto_ok, auto_msg = scripting.check_automation_permission()
    cdp_port = scripting._detect_cdp_port()
    print(f"  Screen Recording : {'OK' if sr else 'MISSING  -> System Settings > Privacy & Security > Screen Recording'}")
    print(f"  Accessibility    : {'OK' if tr else 'MISSING  -> System Settings > Privacy & Security > Accessibility'}")
    print(f"  Automation (OSA) : {'OK' if auto_ok else 'WARN     -> ' + auto_msg}")
    print(f"  Browser CDP Port : {f'OPEN (127.0.0.1:{cdp_port})' if cdp_port else 'not detected (launch Chrome with --remote-debugging-port=9222)'}")
    if args.prompt and not sr:
        Quartz.CGRequestScreenCaptureAccess()
    print("  (grant them to the terminal app you run fastcua from, then restart that terminal)")

    locked = is_screen_locked()
    mons = monitors()
    print("== displays ==")
    if locked or not mons:
        why = "screen is locked (loginwindow)" if locked else "no active display bounds reported (display asleep or locked)"
        print(f"  LOCKED / UNAVAILABLE: {why}")
        r, info = frontmost_window()
        print(f"== frontmost == {info.get('app')} ({info.get('bundle')}) window={r}")
        print("== models ==")
        print(f"  L2 planner : {cfg.planner.model or 'NOT SET (FASTCUA_PLANNER_MODEL)'} @ {cfg.planner.base_url}")
        if cfg.grounder.enabled:
            from . import vlm
            fam = vlm.detect_family(cfg.grounder.model, cfg.grounder_family)
            eff_cm = vlm.effective_coord_mode(cfg.grounder_coord_mode, fam)
            print(f"  L1 grounder: {cfg.grounder.model} @ {cfg.grounder.base_url} [family={fam} coord={eff_cm}]")
        else:
            print(f"  L1 grounder: disabled (AX+OCR only) @ {cfg.grounder.base_url} [{cfg.grounder_coord_mode}]")
        print("== latency == skipped (unlock display to benchmark capture/OCR/grounder)")
        return 1

    for i, m in enumerate(mons):
        f = capture(m)
        print(f"  #{i}: origin=({m.x:.0f},{m.y:.0f}) size={m.w:.0f}x{m.h:.0f}pt  scale={f.px_per_pt:.2f}x  "
              f"-> {f.width}x{f.height}px")

    r, info = frontmost_window()
    print(f"== frontmost == {info.get('app')} ({info.get('bundle')}) window={r}")

    print("== native ==")
    from ._native import load_native
    from .capture import sck_status, start_sck
    nat = load_native()
    if nat is not None and cfg.use_native:
        if cfg.use_sck:
            start_sck(30)
            for _ in range(20):
                st, sq = sck_status()
                if st == 2 and sq > 0:
                    break
                time.sleep(0.025)
        st, sq = sck_status()
        print(f"  native dylib : OK | SCStream: {'RUNNING (seq=' + str(sq) + ')' if st == 2 and sq > 0 else f'state={st} (mss fallback)'}")
    else:
        print("  native dylib : disabled / unavailable (pure Python fallback)")

    print("== latency (median) ==")
    mon = mons[0]
    ms, _ = _bench(lambda: capture(mon), 10)
    print(f"  capture full monitor   : {ms:6.1f} ms")
    ms, (fr, _) = _bench(lambda: capture_active_window(), 10)
    print(f"  capture active window  : {ms:6.1f} ms  ({fr.width}x{fr.height}px)")
    from .stability import thumb
    ms, _ = _bench(lambda: thumb(fr), 20)
    print(f"  diff thumbnail         : {ms:6.1f} ms")
    ms, lines = _bench(lambda: ocr.recognize(fr, cfg.ocr_languages, True), 3)
    print(f"  OCR accurate (window)  : {ms:6.1f} ms  ({len(lines)} lines)")
    ms, _ = _bench(lambda: ocr.recognize(fr, ("en-US",), False), 3)
    print(f"  OCR fast/en (window)   : {ms:6.1f} ms")
    if tr:
        try:
            ms, nodes = _bench(
                lambda: ax.snapshot(
                    info.get("pid"), include_menubar=False,
                    bundle=info.get("bundle", ""), use_native=cfg.use_native,
                    max_nodes=cfg.ax_max_nodes, time_budget_s=1.0,
                ),
                3,
                max_total_s=4.0,
            )
            print(f"  AX snapshot (window)   : {ms:6.1f} ms  ({len(nodes)} nodes)", flush=True)
        except Exception as e:
            print(f"  AX snapshot (window)   : ERROR ({e})", flush=True)
    print("== models ==")
    print(f"  L2 planner : {cfg.planner.model or 'NOT SET (FASTCUA_PLANNER_MODEL)'} @ {cfg.planner.base_url}")
    if cfg.grounder.enabled:
        from . import vlm
        fam = vlm.detect_family(cfg.grounder.model, cfg.grounder_family)
        eff_cm = vlm.effective_coord_mode(cfg.grounder_coord_mode, fam)
        print(f"  L1 grounder: {cfg.grounder.model} @ {cfg.grounder.base_url} [family={fam} coord={eff_cm}]")
        if args.models:
            f = fr.resized(cfg.grounder_max_side)
            ms, pt = _bench(
                lambda: vlm.ground(cfg.grounder, f, "the window close button", cfg.grounder_coord_mode, family=cfg.grounder_family),
                3,
            )
            print(f"  grounder latency       : {ms:6.1f} ms  -> {pt}")
    else:
        print(f"  L1 grounder: disabled (AX+OCR only) @ {cfg.grounder.base_url} [{cfg.grounder_coord_mode}]")
    from .capture import stop_sck
    stop_sck()
    return 0


def _ocr_mode(args) -> str:
    if getattr(args, "ocr", False):
        return "always"
    if getattr(args, "ocr_fast", False):
        return "fast"
    if getattr(args, "no_ocr", False):
        return "never"
    return "auto"


def _shot_flag(args) -> bool | None:
    if getattr(args, "shot", False):
        return True
    if getattr(args, "no_shot", False):
        return False
    return None


def _has_session_start_flags(args) -> bool:
    return any([
        getattr(args, "backend", None) in ("auto", "cdp", "pid", "vm"),
        bool(getattr(args, "task", None)),
        getattr(args, "url", None) is not None,
        getattr(args, "app", None) is not None,
        getattr(args, "cdp_port", None) is not None,
        bool(getattr(args, "virtual_display", False)),
        getattr(args, "window_id", None) is not None,
        getattr(args, "vm_url", None) is not None,
        getattr(args, "vm_name", None) is not None,
        getattr(args, "vm_token", None) is not None,
        getattr(args, "vm_allow_insecure_http", None) is not None,
        getattr(args, "headless", None) is not None,
    ])


def _apply_session_flags(args, cfg, agent, *, is_ephemeral_agent: bool) -> tuple[bool, bool]:
    if getattr(args, "backend", None) == "desktop":
        if getattr(args, "window_id", None) is not None:
            raise ValueError("--window-id cannot target the desktop")
        return True, False
    if _has_session_start_flags(args):
        was_active = agent.in_background
        sess = agent.start_session(
            task=getattr(args, "task", None) or "",
            backend=getattr(args, "backend", None),
            url=getattr(args, "url", None),
            app=getattr(args, "app", None),
            headless=getattr(args, "headless", None),
            cdp_port=getattr(args, "cdp_port", None),
            virtual_display=bool(getattr(args, "virtual_display", False)),
            window_id=getattr(args, "window_id", None),
            vm_url=getattr(args, "vm_url", None),
            vm_name=getattr(args, "vm_name", None),
            vm_token=getattr(args, "vm_token", None),
            vm_allow_insecure_http=getattr(args, "vm_allow_insecure_http", None),
            preview=getattr(args, "preview", None),
        )
        return False, bool(is_ephemeral_agent and sess is not None and not was_active)
    agent._require_live_bg_session()
    if agent.in_background and agent.bg_session is not None and getattr(args, "preview", None) is not None:
        agent.bg_session.ensure_preview(bool(args.preview), owner_pid=cfg.preview_owner_pid)
    return False, False


def cmd_session(args, cfg, agent=None) -> int:
    from .agent import Agent
    a = agent or Agent(cfg)
    a.configure(cfg)
    if args.action == "status":
        print(json.dumps(a.session_status(), ensure_ascii=False, indent=2))
        return 0
    if args.action == "stop":
        closed = a.close_session()
        print("session stopped" if closed else "no active background session")
        return 0
    if args.action == "takeover":
        if not a.in_background or a.bg_session is None:
            print("■ no active background session to take over")
            return 1
        a.bg_session.takeover()
        print(json.dumps(a.bg_session.info_dict(), ensure_ascii=False, indent=2))
        return 0
    if args.action == "resume":
        if not a.in_background or a.bg_session is None:
            print("■ no active background session to resume")
            return 1
        if not a.bg_session.resume():
            print("■ resume cancelled or no longer paused")
            return 1
        print(json.dumps(a.bg_session.info_dict(), ensure_ascii=False, indent=2))
        return 0
    if args.action == "wait-resume":
        if not a.in_background or a.bg_session is None:
            print("■ no active background session")
            return 1
        outcome = a.bg_session.wait_for_resume_event(timeout_s=getattr(args, "timeout", None))
        if outcome == "stopped":
            print("[SESSION_STOPPED] Background session stopped.")
            return 0
        if outcome == "replaced":
            print("[WAIT_REPLACED] Replaced by a newer wait-resume listener.")
            return 0
        if outcome == "timeout":
            print("[WAIT_TIMEOUT] Timed out waiting for user resume.")
            return 1
        a.bg_session.consume_user_intervened()
        a.perc = None
        if not getattr(args, "no_observe", False):
            _print_observation(
                cfg,
                p=None,
                ocr_mode=_ocr_mode(args),
                som=getattr(args, "som", False),
                som_all=getattr(args, "som_all", False),
                shot=_shot_flag(args),
                from_act=False,
                diff_mode=getattr(args, "diff", False),
                agent=a,
            )
        print(
            "⏸▶ [USER_TAKEOVER_RESUMED] User clicked '继续自动' in the PiP preview HUD. "
            "Inspect the updated screen above, determine what the user did, and immediately "
            "continue executing the next step without asking the user to type '继续'."
        )
        return 0
    if args.action == "windows":
        from .bg_macos import list_app_windows
        if not args.app or args.backend not in (None, "pid", "auto"):
            print("■ session windows requires --app for the pid backend")
            return 1
        try:
            print(json.dumps(list_app_windows(args.app), ensure_ascii=False, indent=2))
            return 0
        except (RuntimeError, ValueError) as exc:
            print(f"■ cannot list windows: {exc}")
            return 1
    if args.action == "start":
        if getattr(args, "backend", None) == "desktop":
            if args.window_id is not None:
                print("■ --window-id cannot target the desktop")
                return 1
            a.close_session()
            print(json.dumps({"alive": False, "backend": "desktop"}, ensure_ascii=False, indent=2))
            return 0
        try:
            sess = a.start_session(
                task=args.task or "",
                backend=args.backend,
                url=args.url,
                app=args.app,
                headless=args.headless,
                cdp_port=args.cdp_port,
                virtual_display=bool(args.virtual_display),
                window_id=args.window_id,
                vm_url=args.vm_url,
                vm_name=args.vm_name,
                vm_token=args.vm_token,
                vm_allow_insecure_http=args.vm_allow_insecure_http,
                preview=args.preview,
                reset=bool(args.reset),
                default_to_cdp=True,
            )
        except Exception as e:
            print(f"■ session start failed: {e}")
            return 1
        if sess is None:
            print(json.dumps({"alive": False, "backend": "desktop"}, ensure_ascii=False, indent=2))
            return 0
        print(json.dumps(sess.info_dict(), ensure_ascii=False, indent=2))
        return 0
    return 1


def cmd_observe(args, cfg, agent=None) -> int:
    from .agent import Agent
    from .capture import ScreenLockedError
    if args.delay:
        time.sleep(args.delay)
    is_ephemeral = agent is None
    a = agent or Agent(cfg)
    a.configure(cfg)
    try:
        use_desktop, created_ephemeral = _apply_session_flags(args, cfg, a, is_ephemeral_agent=is_ephemeral)
    except Exception as e:
        print(f"■ session error: {e}")
        return 1
    try:
        with (a.desktop_override() if use_desktop else contextlib.nullcontext()):
            _print_observation(cfg, full=args.full, ocr_mode=_ocr_mode(args),
                               out_path=Path(args.out) if args.out else None,
                               som=args.som, som_all=getattr(args, "som_all", False),
                               roi=args.roi, shot=_shot_flag(args), from_act=False,
                               diff_mode=getattr(args, "diff", False), agent=a)
    except (ScreenLockedError, RuntimeError) as e:
        print(f"■ {e}")
        return 1
    finally:
        if created_ephemeral or (a.bg_session is not None and a.bg_session.stopped_by_user):
            a.close_session()
    return 0


def cmd_act(args, cfg, agent=None) -> int:
    from .agent import Agent
    from .capture import ScreenLockedError, frontmost_window
    from .safety import Aborted
    from .session import TakeoverResumed
    from .skills import SkillStore, normalize_task

    if args.yes_dangerous:
        cfg.confirm_dangerous = False
    if getattr(args, "allow_shell", False):
        cfg.allow_shell = True
    if args.delay:
        time.sleep(args.delay)
    try:
        steps = _load_steps(args.steps)
        params = _parse_params(args.param)
    except Exception as e:
        print(f"■ invalid input: {e}")
        return 1
    is_ephemeral = agent is None
    a = agent or Agent(cfg)
    a.configure(cfg)
    try:
        use_desktop, created_ephemeral = _apply_session_flags(args, cfg, a, is_ephemeral_agent=is_ephemeral)
    except Exception as e:
        print(f"■ session error: {e}")
        return 1
    if use_desktop or not a.in_background:
        a.safety.reset()
    ocr_mode = _ocr_mode(args)
    traj = []
    ok = True
    try:
        with (a.desktop_override() if use_desktop else contextlib.nullcontext()):
            start_bundle = (
                f"fastcua.{a.bg_session.backend}"
                if (a.in_background and a.bg_session is not None)
                else frontmost_window()[1].get("bundle", "")
            ) if args.skill else ""
            for i, st in enumerate(steps):
                has_next_target = i + 1 < len(steps) and steps[i + 1].needs_target
                is_last_observe = i == len(steps) - 1 and not args.no_observe
                want_ocr_last = is_last_observe and ocr_mode in ("always", "fast")
                r = a.execute(
                    st,
                    prefetch_next=(has_next_target or is_last_observe),
                    prefetch_ocr=want_ocr_last,
                    ocr_accurate=(ocr_mode != "fast"),
                )
                if not r.ok:
                    ok = False
                    break
                traj.append((st, None, r.hit, r.before))
            if ok and args.skill and traj:
                key = SkillStore.make_key(normalize_task(args.skill, params), start_bundle)
                a._save_skill(key, args.skill, params, start_bundle, traj)
            if not args.no_observe:
                _print_observation(cfg, p=a.perc if ok else None, ocr_mode=ocr_mode,
                                   out_path=Path(args.out) if args.out else None,
                                   som=args.som, som_all=getattr(args, "som_all", False),
                                   shot=_shot_flag(args), from_act=True, act_ok=ok,
                                   diff_mode=getattr(args, "diff", False), agent=a)
    except TakeoverResumed:
        if not args.no_observe:
            a.perc = None
            try:
                _print_observation(cfg, p=None, ocr_mode=ocr_mode,
                                   out_path=Path(args.out) if args.out else None,
                                   som=args.som, som_all=getattr(args, "som_all", False),
                                   shot=_shot_flag(args), from_act=True, act_ok=False,
                                   diff_mode=getattr(args, "diff", False), agent=a)
            except ScreenLockedError:
                pass
        print(
            "⏸▶ [USER_TAKEOVER_RESUMED] User took over and handed control back; "
            "skipped remaining pre-planned step(s). Re-inspect the updated screen above and decide the next step."
        )
        return 3
    except (Aborted, ScreenLockedError, RuntimeError) as e:
        print(f"■ aborted: {e}")
        return 1
    finally:
        a.safety.stop()
        if created_ephemeral or getattr(args, "close_session", False) or (a.bg_session is not None and a.bg_session.stopped_by_user):
            a.close_session()
    return 0 if ok else 1


def cmd_locate(args, cfg, agent=None) -> int:
    from .capture import ScreenLockedError
    from .grounding import Grounder, Perception
    from .plan import Step
    from .safety import Aborted
    from .session import TakeoverResumed
    if args.delay:
        print(f"switch to the target window... ({args.delay}s)")
        time.sleep(args.delay)
    t = time.monotonic()
    ocr_m = _ocr_mode(args)
    try:
        sess = agent._require_live_bg_session() if agent is not None else None
        in_bg = sess is not None
        start_rev = sess.takeover_rev if sess is not None else None
        if sess is not None and (sess.paused or sess.user_intervened):
            agent.perc = None
            if args.move or args.click:
                agent._wait_if_paused(sess, raise_if_intervened=True)
                start_rev = sess.takeover_rev
        if agent is not None and agent.perc is not None:
            p = agent.perc
            if ocr_m in ("always", "fast"):
                p.ocr_future(accurate=(ocr_m != "fast"))
        elif in_bg:
            p = agent.observe(
                fresh=True,
                ax_on=True,
                ocr_on=(ocr_m == "always"),
                ocr_accurate=(ocr_m != "fast"),
                consume_intervened=False,
            )
        else:
            p = Perception(cfg, capture_frame=(ocr_m in ("always", "fast"))).prefetch(
                ax_on=True, ocr_on=(ocr_m == "always"),
            )
            if ocr_m == "fast":
                p.ocr_future(accurate=False)
        t_cap = (time.monotonic() - t) * 1000
        step = Step("click", label=args.label, target=args.target, role=args.role,
                    near=getattr(args, "near", None), index=getattr(args, "index", None),
                    som=args.som, roi=args.roi)
        hit = Grounder(cfg).locate(step, p)
    except TakeoverResumed:
        print("⏸▶ [USER_TAKEOVER_RESUMED] User took over; cached locate/action aborted.")
        return 3
    except (Aborted, ScreenLockedError, RuntimeError) as e:
        print(f"■ {e}")
        return 1
    print(f"capture {t_cap:.0f} ms | perception {p.timings}")
    if not hit:
        print("NOT FOUND")
        return 1
    print(f"hit ({hit.x:.0f},{hit.y:.0f}) via {hit.source} conf={hit.conf:.2f} in {hit.ms:.0f} ms  {hit.detail}")
    if args.move or args.click:
        try:
            if in_bg and sess is not None and agent is not None:
                if sess.paused or sess.user_intervened:
                    agent.perc = None
                    agent._wait_if_paused(sess, raise_if_intervened=True)
                agent._assert_pinned_bg_session(sess, start_rev)
                inp = sess.input
                inp.click(hit.x, hit.y) if args.click else inp.move(hit.x, hit.y)
                if p.has_frame:
                    sess.push_preview(
                        p.frame,
                        cursor_xy=(hit.x, hit.y),
                        click=bool(args.click),
                        status=f"locate {args.label or args.target or ''}",
                        bump_step=True,
                    )
            else:
                from .actions import Input
                inp = Input(cfg.click_hold_ms)
                inp.click(hit.x, hit.y) if args.click else inp.move(hit.x, hit.y)
        except TakeoverResumed:
            print("⏸▶ [USER_TAKEOVER_RESUMED] User took over; locate action aborted.")
            return 3
        except (Aborted, RuntimeError) as e:
            print(f"■ {e}")
            return 1
    return 0


def cmd_run(args, cfg, agent=None) -> int:
    from .agent import Agent
    try:
        params = _parse_params(args.param)
        steps = _load_steps(args.steps) if args.steps else None
    except Exception as e:
        print(f"■ invalid input: {e}")
        return 1
    if args.yes_dangerous:
        cfg.confirm_dangerous = False
    if getattr(args, "allow_shell", False):
        cfg.allow_shell = True
    if getattr(args, "no_auto_script", False):
        cfg.auto_script = False
    if getattr(args, "planner_mode", None):
        cfg.planner_mode = args.planner_mode
    if args.delay:
        print(f"starting in {args.delay}s — focus the target app ...")
        time.sleep(args.delay)
    a = agent or Agent(cfg)
    a.configure(cfg)
    return 0 if a.run(args.task, params, use_skills=not args.no_skills, steps=steps, realtime=getattr(args, "realtime", False)) else 1


def cmd_live(args, cfg, agent=None) -> int:
    from .geometry import Rect
    if args.yes_dangerous:
        cfg.confirm_dangerous = False
    if args.max_side is not None:
        cfg.realtime_max_side = args.max_side
    if args.quality is not None:
        cfg.realtime_jpeg_quality = max(30, min(95, args.quality))
    if args.coord_mode:
        cfg.realtime_coord_mode = args.coord_mode
    if args.max_tokens is not None:
        cfg.realtime_max_tokens = args.max_tokens
    region = None
    if args.region:
        try:
            parts = [float(p.strip()) for p in args.region.split(",")]
            if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0:
                raise ValueError("expected x,y,w,h with w>0, h>0")
            region = Rect(parts[0], parts[1], parts[2], parts[3])
        except Exception as e:
            print(f"■ invalid --region {args.region!r}: {e}")
            return 1
    from .agent import Agent
    if args.delay:
        print(f"starting realtime mode in {args.delay}s — focus the target window ...")
        time.sleep(args.delay)
    a = agent or Agent(cfg)
    a.configure(cfg)
    try:
        ok = a.run_realtime(
            args.task,
            region=region,
            full=args.full,
            max_turns=args.max_turns,
            wait_change_ms=args.wait_change_ms,
            backend=args.backend,
            preview=args.preview,
            url=args.url,
            app=args.app,
            headless=args.headless,
            cdp_port=args.cdp_port,
            vm_url=args.vm_url,
            vm_name=args.vm_name,
            vm_token=args.vm_token,
            vm_allow_insecure_http=args.vm_allow_insecure_http,
            virtual_display=args.virtual_display,
            window_id=args.window_id,
        )
    except Exception as e:
        print(f"■ live error: {e}")
        return 1
    return 0 if ok else 1


def cmd_vm_agent(args, cfg, agent=None) -> int:
    from .vm_backend import VMBridgeServer
    token = args.token if args.token is not None else cfg.vm_token
    srv = VMBridgeServer(host=args.host, port=args.port, token=token)
    srv.serve_forever()
    return 0


def cmd_replay(args, cfg, agent=None) -> int:
    from .agent import Agent
    from .capture import ScreenLockedError, frontmost_window, is_screen_locked
    from .skills import normalize_task
    try:
        params = _parse_params(args.param)
    except Exception as e:
        print(f"■ invalid input: {e}")
        return 1
    if args.yes_dangerous:
        cfg.confirm_dangerous = False
    if args.delay:
        time.sleep(args.delay)
    a = agent or Agent(cfg)
    a.configure(cfg)
    if is_screen_locked():
        print("■ macOS screen is locked (CGSSessionScreenIsLocked); unlock display first")
        return 1
    _, info = frontmost_window()
    sk = a.skills.find_for_task(normalize_task(args.task, params), info.get("bundle", ""))
    if sk is None:
        print("L0_MISS")
        return 2
    ok = a.run(args.task, params, use_skills=True, replay_only=True)
    if not args.no_observe:
        try:
            _print_observation(cfg, p=a.perc if ok else None, ocr_mode="auto",
                               som=args.som, shot=_shot_flag(args), from_act=True, act_ok=ok,
                               diff_mode=getattr(args, "diff", False), agent=a)
        except ScreenLockedError as e:
            print(f"■ {e}")
            return 1
    return 0 if ok else 1


def cmd_probe(args, cfg, agent=None) -> int:
    from . import scripting
    out: dict = {}
    if args.task:
        route = scripting.route_task(args.task)
        out["task"] = args.task
        out["auto_script"] = None if route is None else {
            "kind": route.kind,
            "category": route.category,
            "command": route.command,
            "reason": route.reason,
            "dangerous": route.dangerous,
        }
    if not args.task or args.app:
        if args.app:
            app_name, bundle, pid = args.app, "", None
        else:
            from .capture import frontmost_window
            _, info = frontmost_window()
            app_name = info.get("app", "")
            bundle = info.get("bundle", "")
            pid = info.get("pid")
        cap = scripting.probe_app_scriptability(app_name, bundle, pid)
        out["capability"] = cap.to_dict()
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_cdp(args, cfg, agent=None) -> int:
    from . import cdp
    ok, msg = cdp.run_cdp(
        args.op,
        selector=args.selector or "",
        text=args.text or "",
        value=args.value or "",
        url=args.url or "",
        expression=args.expr or "",
        port=args.port,
        tab_index=args.tab,
    )
    print(msg)
    return 0 if ok else 1


def cmd_report(args, cfg, agent=None) -> int:
    from . import report
    run_dir = Path(args.run_dir) if args.run_dir else report.latest_run_dir(cfg.runs_dir)
    if run_dir is None:
        print(f"no run logs found under {cfg.runs_dir}")
        return 1
    out_path = Path(args.out) if args.out else None
    dest = report.generate_report(run_dir, out_path)
    print(f"report generated: {dest}")
    return 0


def cmd_bench(args, cfg, agent=None) -> int:
    from . import evals
    cats = set(args.category) if args.category else None
    ag = None
    if args.live:
        from .agent import Agent
        ag = agent or Agent(cfg, verbose=False)
    res = evals.run_benchmark(
        agent=ag,
        dry_run=not args.live,
        categories=cats,
        out_path=Path(args.out) if args.out else None,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["passed"] == res["total"] else 1


def cmd_skills(args, cfg, agent=None) -> int:
    from .skills import SkillStore
    st = SkillStore(cfg.skills_dir)
    if args.action == "list":
        for s in st.list():
            print(f"{s.key}  {s.bundle:<28} ok={s.successes} fail={s.failures} steps={len(s.steps)}  {s.task}")
    elif args.action == "clear":
        for s in st.list():
            st.delete(s.key)
        print("cleared")
    elif args.action == "rm":
        st.delete(args.key)
    return 0


def cmd_daemon(args) -> int:
    sp = _sock_path()
    if args.action == "start":
        ok = _ensure_daemon(check_fresh=True)
        print("daemon running" if ok else "failed to start daemon")
        return 0 if ok else 1
    if args.action == "stop":
        stopped = _stop_existing_daemon()
        print("stopped" if stopped else "daemon not running")
        return 0
    if args.action == "status":
        if not sp.exists():
            print("stopped")
            return 1
        try:
            pong = _rpc("ping", timeout=0.5)
            print(f"running pid={pong.get('pid')} stale={abs(float(pong.get('mtime', 0)) - _src_mtime()) >= 1e-3}")
            return 0
        except Exception as e:
            print(f"unreachable ({e})")
            return 1
    return 1


def _add_session_flags(p: argparse.ArgumentParser, *, include_reset: bool = False, include_close: bool = False) -> None:
    p.add_argument("--backend", choices=["auto", "desktop", "cdp", "pid", "vm"], default=None, help="execution backend: auto, desktop, cdp (isolated browser), pid (background macOS app), vm")
    p.add_argument("--task", default=None, help="natural-language task hint for auto backend selection")
    p.add_argument("--url", default=None, help="initial or target URL for --backend cdp")
    p.add_argument("--app", default=None, help="target macOS application name for --backend pid")
    p.add_argument("--window-id", type=int, help="bind a window listed by session windows --app NAME")
    p.add_argument("--headless", action=argparse.BooleanOptionalAction, default=None, help="run --backend cdp headless (omit: hidden headed window for takeover; --headless: headless Chromium; --no-headless: visible window)")
    p.add_argument("--preview", action=argparse.BooleanOptionalAction, default=None, help="show top-right floating PiP preview HUD (default on)")
    p.add_argument("--cdp-port", type=int, default=None, help="attach to or launch --backend cdp on this local port")
    p.add_argument("--virtual-display", action="store_true", help="move --backend pid app onto headless CGVirtualDisplay when available")
    p.add_argument("--vm-url", default=None, help="guest vm-agent HTTP endpoint for --backend vm")
    p.add_argument("--vm-name", default=None, help="local lume/tart VM name for --backend vm")
    p.add_argument("--vm-token", default=None, help="bearer token for vm-agent auth")
    p.add_argument("--vm-allow-insecure-http", action="store_true", default=None, help="allow plaintext HTTP to non-loopback VM hosts")
    if include_reset:
        p.add_argument("--reset", action="store_true", help="reset session task state and reload the bound page (reuses compatible browser profile unless backend/options changed)")
    if include_close:
        p.add_argument("--close-session", action="store_true", help="close the active background session after this batch")


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser("fastcua", description="Fast tiered computer-use agent for macOS")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument("--no-daemon", action="store_true", help="run directly in this process without the background daemon")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("doctor", help="check permissions + benchmark perception latency")
    d.add_argument("--prompt", action="store_true", help="trigger the macOS permission prompts")
    d.add_argument("--models", action="store_true", help="also benchmark the grounder endpoint")

    ss = sub.add_parser("session", help="manage persistent isolated background session (cdp/pid/vm + PiP preview)")
    ss.add_argument("action", choices=["start", "windows", "status", "stop", "takeover", "resume", "wait-resume"])
    ss.add_argument("--no-observe", action="store_true", help="skip printing observation after wait-resume")
    ss.add_argument("--ocr", action="store_true")
    ss.add_argument("--ocr-fast", action="store_true")
    ss.add_argument("--no-ocr", action="store_true")
    ss.add_argument("--diff", action="store_true")
    ss.add_argument("--som", action="store_true")
    ss.add_argument("--som-all", action="store_true")
    ss.add_argument("--shot", action="store_true")
    ss.add_argument("--no-shot", action="store_true")
    ss.add_argument("--timeout", type=float, default=None, help="optional timeout seconds for wait-resume")
    _add_session_flags(ss, include_reset=True)

    o = sub.add_parser("observe", help="capture active window or background session + AX tree + optional OCR + screenshot")
    o.add_argument("--ocr", action="store_true", help="always run accurate Vision OCR")
    o.add_argument("--ocr-fast", action="store_true", help="run fast ASCII/EN Vision OCR (~30ms)")
    o.add_argument("--no-ocr", action="store_true", help="skip OCR even if AX tree is sparse")
    o.add_argument("--full", action="store_true", help="capture whole virtual screen")
    o.add_argument("--som", action="store_true", help="draw numbered SoM boxes for unlabeled controls on screenshot")
    o.add_argument("--som-all", action="store_true", help="draw numbered SoM boxes for ALL interactive controls")
    o.add_argument("--roi", help="crop observation to preset ('top-right','toolbar',...) or x1,y1,x2,y2 (0..1)")
    o.add_argument("--diff", action="store_true", help="show only +/- AX/OCR line changes since previous observation")
    o.add_argument("--shot", action="store_true", help="force saving screenshot")
    o.add_argument("--no-shot", action="store_true", help="skip encoding/saving observe.jpg")
    o.add_argument("--out", help="screenshot output path (default ~/.fastcua/tmp/observe.jpg)")
    o.add_argument("--delay", type=float, default=0)
    _add_session_flags(o)

    a = sub.add_parser("act", help="execute semantic step(s) JSON via L1 grounding, then observe")
    a.add_argument("steps", help="JSON step/list, @file.json, or - for stdin")
    a.add_argument("--skill", help="save successful sequence as an L0 skill under this task name")
    a.add_argument("--param", "-p", action="append", help="name=value for --skill parameterization")
    a.add_argument("--ocr", action="store_true")
    a.add_argument("--ocr-fast", action="store_true")
    a.add_argument("--no-ocr", action="store_true")
    a.add_argument("--no-observe", action="store_true")
    a.add_argument("--diff", action="store_true")
    a.add_argument("--som", action="store_true")
    a.add_argument("--som-all", action="store_true")
    a.add_argument("--allow-shell", action="store_true", help="allow hybrid 'shell' steps in this batch")
    a.add_argument("--shot", action="store_true")
    a.add_argument("--no-shot", action="store_true")
    a.add_argument("--out")
    a.add_argument("--delay", type=float, default=0)
    a.add_argument("--yes-dangerous", action="store_true")
    _add_session_flags(a, include_close=True)

    l = sub.add_parser("locate", help="debug L1 grounding for one element")
    l.add_argument("label", nargs="?")
    l.add_argument("--target")
    l.add_argument("--role")
    l.add_argument("--near", help="nearby text anchor to disambiguate duplicate elements")
    l.add_argument("--index", type=int, help="1-based candidate index for duplicate elements")
    l.add_argument("--som", type=int, help="locate Set-of-Mark unlabeled element #N")
    l.add_argument("--roi", help="restrict locate / crop VLM to preset or x1,y1,x2,y2 (0..1)")
    l.add_argument("--ocr", action="store_true")
    l.add_argument("--ocr-fast", action="store_true")
    l.add_argument("--delay", type=float, default=0)
    l.add_argument("--move", action="store_true")
    l.add_argument("--click", action="store_true")

    r = sub.add_parser("run", help="run a task (L0 replay -> --steps or L2 planner)")
    r.add_argument("task")
    r.add_argument("--param", "-p", action="append", help="name=value (makes the cached skill reusable)")
    r.add_argument("--steps", help="optional JSON step list (runs without L2 planner and caches L0)")
    r.add_argument("--delay", type=float, default=0)
    r.add_argument("--no-skills", action="store_true")
    r.add_argument("--allow-shell", action="store_true", help="enable hybrid shell steps in planner")
    r.add_argument("--no-auto-script", action="store_true", help="disable macOS automatic script routing & AppleScript hints")
    r.add_argument("--planner-mode", choices=["auto", "tools", "json"], help="L2 planner protocol (default: auto)")
    r.add_argument("--realtime", action="store_true", help="use pure-vision streaming RIL loop (zero AX/OCR/settle)")
    r.add_argument("--yes-dangerous", action="store_true")

    lv = sub.add_parser("live", help="pure-vision high-frequency RIL mode (Canvas, games, Aim Trainer, background backends)")
    lv.add_argument("task")
    lv.add_argument("--backend", choices=["auto", "desktop", "cdp", "pid", "vm"], default=None, help="execution backend: auto (default, inferred from task), desktop, cdp (isolated browser), pid (background macOS app), vm (local VM)")
    lv.add_argument("--preview", action=argparse.BooleanOptionalAction, default=None, help="show top-right floating PiP preview HUD (default: on; pass --no-preview to disable)")
    lv.add_argument("--url", default=None, help="initial URL for --backend cdp")
    lv.add_argument("--headless", action="store_true", help="run --backend cdp browser headless")
    lv.add_argument("--cdp-port", type=int, default=None, help="attach to or launch --backend cdp on this local port")
    lv.add_argument("--app", default=None, help="target macOS application name for --backend pid")
    lv.add_argument("--window-id", type=int, help="bind a window listed by session windows --app NAME")
    lv.add_argument("--virtual-display", action="store_true", help="move --backend pid app onto a headless CGVirtualDisplay when available")
    lv.add_argument("--vm-url", default=None, help="guest vm-agent HTTP endpoint for --backend vm (host and port)")
    lv.add_argument("--vm-name", default=None, help="local lume/tart VM name for --backend vm auto-IP discovery")
    lv.add_argument("--vm-token", default=None, help="bearer token for vm-agent auth (or set FASTCUA_VM_TOKEN)")
    lv.add_argument("--vm-allow-insecure-http", action="store_true", default=None, help="explicitly allow plaintext HTTP to non-loopback VM hosts (unsafe on untrusted networks)")
    lv.add_argument("--max-turns", type=int, default=None, help="maximum interaction turns (default: 60)")
    lv.add_argument("--max-side", type=int, default=None, help="max image side in pixels (default: 1024)")
    lv.add_argument("--quality", type=int, default=None, help="JPEG quality 30-95 (default: 72)")
    lv.add_argument("--max-tokens", type=int, default=None, help="max output tokens per turn (default: 96)")
    lv.add_argument("--coord-mode", choices=["rel1000", "abs", "rel1"], help="RIL coordinate system (default: rel1000)")
    lv.add_argument("--region", help="capture fixed screen region x,y,w,h in points")
    lv.add_argument("--full", action="store_true", help="capture whole virtual screen instead of active window")
    lv.add_argument("--wait-change-ms", type=float, default=None, help="optional post-action change wait cap in ms (default: 0)")
    lv.add_argument("--delay", type=float, default=0)
    lv.add_argument("--yes-dangerous", action="store_true")

    va = sub.add_parser("vm-agent", help="run lightweight HTTP screen+input bridge inside a guest VM")
    va.add_argument("--host", default="127.0.0.1", help="bind host (default: 127.0.0.1; non-loopback requires --token)")
    va.add_argument("--port", type=int, default=8765, help="bind port (default: 8765)")
    va.add_argument("--token", default=None, help="bearer auth token (required for non-loopback --host; or set FASTCUA_VM_TOKEN)")

    pr = sub.add_parser("probe", help="check macOS script auto-routing for a task or app scriptability")
    pr.add_argument("task", nargs="?", help="optional natural-language task to test deterministic script routing")
    pr.add_argument("--app", help="optional macOS app name to probe instead of frontmost app")

    rp = sub.add_parser("replay", help="replay an L0 cached skill only (exit 2 on miss)")
    rp.add_argument("task")
    rp.add_argument("--param", "-p", action="append")
    rp.add_argument("--delay", type=float, default=0)
    rp.add_argument("--no-observe", action="store_true")
    rp.add_argument("--diff", action="store_true")
    rp.add_argument("--som", action="store_true")
    rp.add_argument("--shot", action="store_true")
    rp.add_argument("--no-shot", action="store_true")
    rp.add_argument("--yes-dangerous", action="store_true")

    s = sub.add_parser("skills", help="manage L0 cached skills")
    s.add_argument("action", choices=["list", "clear", "rm"])
    s.add_argument("key", nargs="?")

    cp = sub.add_parser("cdp", help="control Chromium/Chrome/Edge/Arc directly via local CDP port")
    cp.add_argument("op", choices=["tabs", "dom", "text", "click", "type", "navigate", "eval"], default="dom", nargs="?")
    cp.add_argument("--selector", default="", help="CSS selector for click/type")
    cp.add_argument("--text", default="", help="visible text or input label for click/type")
    cp.add_argument("--value", default="", help="value to type")
    cp.add_argument("--url", default="", help="URL for navigate")
    cp.add_argument("--expr", default="", help="JS expression for eval")
    cp.add_argument("--port", type=int, default=None, help="CDP port (default auto 9222/9229)")
    cp.add_argument("--tab", type=int, default=0, help="0-based tab index")

    rp_html = sub.add_parser("report", help="generate a single-file HTML visual replay timeline for a run log")
    rp_html.add_argument("run_dir", nargs="?", default=None, help="run directory (defaults to latest in ~/.fastcua/runs)")
    rp_html.add_argument("--out", default=None, help="output HTML path")

    bn = sub.add_parser("bench", help="run built-in macOS Computer Use benchmark suite")
    bn.add_argument("--live", action="store_true", help="execute tasks live instead of dry-run routing check")
    bn.add_argument("--category", action="append", default=[], help="filter category (system|app_script|browser|gui)")
    bn.add_argument("--out", default=None, help="save benchmark JSON summary to path")

    dm = sub.add_parser("daemon", help="manage the warm background daemon")
    dm.add_argument("action", choices=["start", "stop", "status"])

    sub.add_parser("mcp", help="run persistent stdio MCP server (zero process-spawn overhead)")
    return ap


def dispatch(argv=None, cfg=None, agent=None) -> int:
    from .config import Config
    args = _build_parser().parse_args(argv)
    if args.cmd == "daemon":
        return cmd_daemon(args)
    if args.cmd == "mcp":
        from .mcp_server import serve
        return serve()
    cfg = cfg or Config()
    return {
        "doctor": cmd_doctor, "session": cmd_session, "observe": cmd_observe, "act": cmd_act,
        "locate": cmd_locate, "run": cmd_run, "live": cmd_live, "vm-agent": cmd_vm_agent,
        "probe": cmd_probe, "cdp": cmd_cdp, "report": cmd_report, "bench": cmd_bench,
        "replay": cmd_replay, "skills": cmd_skills,
    }[args.cmd](args, cfg, agent)


_DAEMON_CMDS = {"session", "observe", "act", "locate", "run", "live", "replay", "probe", "cdp"}
_SESSION_SCOPED_CMDS = {"observe", "act", "locate", "run", "live", "replay"}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = _build_parser().parse_args(argv)
    if args.cmd == "daemon":
        return cmd_daemon(args)
    if args.cmd == "mcp":
        from .mcp_server import serve
        return serve()
    if args.cmd == "session" and (args.no_daemon or os.environ.get("FASTCUA_NO_DAEMON") == "1"):
        print("■ fastcua session requires the background daemon (omit --no-daemon)")
        return 1
    explicit_desktop = getattr(args, "backend", None) == "desktop"
    active_marker = (
        None
        if (explicit_desktop or args.cmd not in _SESSION_SCOPED_CMDS)
        else _read_active_session_marker()
    )
    if isinstance(active_marker, dict) and active_marker.get("state") == "disconnected":
        reason = active_marker.get("reason") or "background session disconnected"
        print(
            f"■ background session disconnected or marker corrupted ({reason}); "
            "refusing local desktop fallback. Run 'fastcua session stop' / 'fastcua session start' "
            "or pass '--backend desktop' explicitly."
        )
        return 1
    if (
        isinstance(active_marker, dict)
        and active_marker.get("state") == "active"
        and (args.no_daemon or os.environ.get("FASTCUA_NO_DAEMON") == "1")
    ):
        print(
            "■ active background session exists; refusing --no-daemon local desktop fallback. "
            "Pass '--backend desktop' explicitly or stop the session first."
        )
        return 1
    if active_marker and args.cmd == "live" and not (
        args.backend in ("cdp", "pid", "vm") or args.url or args.app or args.vm_url
        or args.vm_name or args.cdp_port is not None
    ):
        print("■ active session: use run --realtime to continue, or specify an independent --backend")
        return 1
    if args.cmd == "act" and getattr(args, "steps", None) == "-":
        stdin_data = sys.stdin.read()
        for idx in range(len(argv)):
            if argv[idx] == "-" and idx > 0:
                argv[idx] = stdin_data
                break
    elif args.cmd == "run" and getattr(args, "steps", None) == "-":
        stdin_data = sys.stdin.read()
        for idx in range(len(argv)):
            if argv[idx] == "--steps" and idx + 1 < len(argv) and argv[idx + 1] == "-":
                argv[idx + 1] = stdin_data
                break
            if argv[idx] == "--steps=-":
                argv[idx] = f"--steps={stdin_data}"
                break
    use_daemon = (
        args.cmd in _DAEMON_CMDS
        and not args.no_daemon
        and os.environ.get("FASTCUA_NO_DAEMON") != "1"
        and args.cmd != "live"
    )
    if use_daemon:
        expected_sid = active_marker.get("session_id") if isinstance(active_marker, dict) else None
        if not _ensure_daemon():
            if args.cmd == "session":
                print("■ fastcua session failed to connect to background daemon")
                return 1
            if expected_sid:
                print("■ active background session cannot be reached (daemon unavailable); refusing local desktop fallback")
                return 1
        else:
            env = {k: v for k, v in os.environ.items() if k.startswith(("FASTCUA_", "OPENAI_"))}
            want_mtime = _src_mtime()
            payload: dict = {"argv": argv, "env": env, "cwd": os.getcwd(), "mtime": want_mtime}
            if ((args.cmd == "session" and args.action == "start")
                    or args.cmd in ("act", "observe", "run") and
                    (_has_session_start_flags(args) or getattr(args, "preview", None) is True)):
                from .preview_owner import caller_pid
                payload["preview_owner_pid"] = caller_pid()
            if expected_sid:
                payload["expected_session_id"] = expected_sid
            if args.cmd == "session" and getattr(args, "action", None) == "wait-resume":
                rpc_timeout: float | None = None
            elif args.cmd in ("act", "observe"):
                rpc_timeout = 3600.0
            else:
                rpc_timeout = 600.0
            for attempt in range(2):
                try:
                    resp = _rpc("cli", payload, timeout=rpc_timeout)
                    if resp.get("stale") and attempt == 0:
                        if expected_sid:
                            print("■ daemon restarted/stale while background session was active; refusing desktop fallback")
                            return 1
                        old_pid = _read_daemon_pid()
                        _stop_existing_daemon()
                        if _spawn_daemon(exclude_pid=old_pid):
                            continue
                        break
                    out = resp.get("out", "")
                    if out:
                        sys.stdout.write(out)
                        sys.stdout.flush()
                    return int(resp.get("code", 0))
                except (ConnectionRefusedError, FileNotFoundError):
                    if expected_sid:
                        print("■ background session lost or daemon unreachable; refusing local desktop fallback")
                        return 1
                    if attempt == 0:
                        _sock_path().unlink(missing_ok=True)
                        if _spawn_daemon():
                            continue
                    if args.cmd == "session":
                        print("■ fastcua session failed to reach background daemon")
                        return 1
                    break  # daemon never accepted connection -> safe local fallback
                except Exception as e:
                    if expected_sid:
                        print(f"■ daemon RPC failed ({e}) with active background session; refusing local desktop fallback")
                        return 1
                    is_side_effecting = (
                        args.cmd in ("session", "act", "run", "live", "replay")
                        or (args.cmd == "observe" and _has_session_start_flags(args))
                        or (args.cmd == "locate" and (getattr(args, "click", False) or getattr(args, "move", False)))
                        or (args.cmd == "cdp" and getattr(args, "op", "dom") in ("click", "type", "navigate", "eval"))
                    )
                    if is_side_effecting:
                        print(f"■ daemon RPC failed ({e}); refusing to re-execute side-effecting command '{args.cmd}'")
                        return 1
                    break  # read-only observe/locate can fall back locally
    return dispatch(argv)


if __name__ == "__main__":
    sys.exit(main())
