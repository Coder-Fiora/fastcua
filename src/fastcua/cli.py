"""fastcua CLI: doctor | observe | act | locate | run | replay | skills | daemon.

Top-level keeps stdlib-only imports so thin-client calls via the daemon start in ~15ms.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path


def _home_dir() -> Path:
    return Path(os.environ.get("FASTCUA_HOME_DIR", str(Path.home() / ".fastcua")))


def _sock_path() -> Path:
    return _home_dir() / "daemon.sock"


def _src_mtime() -> float:
    root = Path(__file__).resolve().parent
    return max((p.stat().st_mtime for p in root.glob("*.py")), default=0.0)


def _rpc(op: str, payload: dict | None = None, timeout: float = 120.0) -> dict:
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


def _ensure_daemon() -> bool:
    sp = _sock_path()
    want_mtime = _src_mtime()
    if sp.exists():
        try:
            pong = _rpc("ping", timeout=0.5)
            if pong.get("ok") and abs(float(pong.get("mtime", 0)) - want_mtime) < 1e-3:
                return True
            _rpc("stop", timeout=0.5)  # stale code -> replace daemon
            time.sleep(0.05)
        except Exception:
            sp.unlink(missing_ok=True)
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
                if _rpc("ping", timeout=0.3).get("ok"):
                    return True
            except Exception:
                pass
        time.sleep(0.03)
    return False


# ------------------------------------------------------------------ heavy commands (lazy imports)

def _bench(fn, n=10):
    import statistics
    ts = []
    out = None
    for _ in range(n):
        t = time.monotonic()
        out = fn()
        ts.append((time.monotonic() - t) * 1000)
    return statistics.median(ts), out


def _load_steps(spec: str):
    from .plan import Step
    raw = sys.stdin.read() if spec == "-" else (Path(spec[1:]).read_text() if spec.startswith("@") else spec)
    data = json.loads(raw)
    if isinstance(data, dict):
        data = data.get("steps", [data]) if "steps" in data and "action" not in data else [data]
    return [Step.from_dict(d) for d in data]


def _print_observation(cfg, *, p=None, full: bool = False, ocr_mode: str = "auto",
                       out_path: Path | None = None) -> None:
    from . import ax
    from .capture import capture, frontmost_window
    from .grounding import Perception

    if p is None:
        if full:
            _, info = frontmost_window()
            frame = capture()
        else:
            frame, info = None, None
        p = Perception(cfg, frame=frame, info=info).prefetch(
            ax_on=True, ocr_on=(ocr_mode == "always"))
        if ocr_mode == "fast":
            p.ocr_future(accurate=False)
    elif ocr_mode in ("always", "fast"):
        p.ocr_future(accurate=(ocr_mode != "fast"))
    shot_path = out_path or (cfg.home / "tmp" / "observe.jpg")
    shot_path.parent.mkdir(parents=True, exist_ok=True)
    shot_path.write_bytes(p.frame.resized(cfg.planner_max_side).encode_jpeg(80))

    nodes = p.ax_nodes() if ax.is_trusted() else []
    sr = p.frame.screen_rect
    ax_txt = ax.summarize(nodes, limit=80, clip=sr)
    ax_lines = ax_txt.splitlines() if ax_txt else []

    print(f"app: {p.info.get('app', '?')} ({p.info.get('bundle', '')}) | title: {p.info.get('window_title', '')!r}")
    print(f"rect: ({sr.x:.0f},{sr.y:.0f}) {sr.w:.0f}x{sr.h:.0f}pt | screenshot: {shot_path}")
    print(f"ax ({len(ax_lines)} shown / {len(nodes)} total):")
    print(ax_txt or "  (none)")

    run_ocr = ocr_mode in ("always", "fast") or (ocr_mode == "auto" and len(ax_lines) < 6)
    if run_ocr:
        lines = p.ocr_lines(accurate=(ocr_mode != "fast"))
        print(f"ocr ({len(lines)} lines):")
        for ln in lines[:80]:
            print(f"  ({ln.rect.cx:.0f},{ln.rect.cy:.0f}) {ln.text}")


def cmd_doctor(args, cfg, agent=None) -> int:
    import Quartz
    from . import ax, ocr
    from .capture import capture, capture_active_window, frontmost_window, monitors

    print("== permissions ==")
    sr = bool(Quartz.CGPreflightScreenCaptureAccess())
    tr = ax.is_trusted(prompt=args.prompt)
    print(f"  Screen Recording : {'OK' if sr else 'MISSING  -> System Settings > Privacy & Security > Screen Recording'}")
    print(f"  Accessibility    : {'OK' if tr else 'MISSING  -> System Settings > Privacy & Security > Accessibility'}")
    if args.prompt and not sr:
        Quartz.CGRequestScreenCaptureAccess()
    print("  (grant them to the terminal app you run fastcua from, then restart that terminal)")

    print("== displays ==")
    for i, m in enumerate(monitors()):
        f = capture(m)
        print(f"  #{i}: origin=({m.x:.0f},{m.y:.0f}) size={m.w:.0f}x{m.h:.0f}pt  scale={f.px_per_pt:.2f}x  "
              f"-> {f.width}x{f.height}px")

    r, info = frontmost_window()
    print(f"== frontmost == {info.get('app')} ({info.get('bundle')}) window={r}")

    print("== latency (median) ==")
    mon = monitors()[0]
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
        ms, nodes = _bench(lambda: ax.snapshot(info.get("pid"), include_menubar=False,
                                               max_nodes=cfg.ax_max_nodes, time_budget_s=2.0), 3)
        print(f"  AX snapshot (window)   : {ms:6.1f} ms  ({len(nodes)} nodes)")
    print("== models ==")
    print(f"  L2 planner : {cfg.planner.model or 'NOT SET (FASTCUA_PLANNER_MODEL)'} @ {cfg.planner.base_url}")
    print(f"  L1 grounder: {cfg.grounder.model or 'disabled (AX+OCR only)'} @ {cfg.grounder.base_url} "
          f"[{cfg.grounder_coord_mode}]")
    if cfg.grounder.enabled and args.models:
        from . import vlm
        f = fr.resized(cfg.grounder_max_side)
        ms, pt = _bench(lambda: vlm.ground(cfg.grounder, f, "the window close button", cfg.grounder_coord_mode), 3)
        print(f"  grounder latency       : {ms:6.1f} ms  -> {pt}")
    return 0


def _ocr_mode(args) -> str:
    if getattr(args, "ocr", False):
        return "always"
    if getattr(args, "ocr_fast", False):
        return "fast"
    if getattr(args, "no_ocr", False):
        return "never"
    return "auto"


def cmd_observe(args, cfg, agent=None) -> int:
    if args.delay:
        time.sleep(args.delay)
    _print_observation(cfg, full=args.full, ocr_mode=_ocr_mode(args),
                       out_path=Path(args.out) if args.out else None)
    return 0


def cmd_act(args, cfg, agent=None) -> int:
    from .agent import Agent
    from .capture import frontmost_window
    from .safety import Aborted
    from .skills import SkillStore, normalize_task

    if args.yes_dangerous:
        cfg.confirm_dangerous = False
    if args.delay:
        time.sleep(args.delay)
    steps = _load_steps(args.steps)
    params = dict(kv.split("=", 1) for kv in args.param or [])
    a = agent or Agent(cfg)
    a.configure(cfg)
    start_bundle = frontmost_window()[1].get("bundle", "") if args.skill else ""
    ocr_mode = _ocr_mode(args)
    traj = []
    ok = True
    try:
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
    except Aborted as e:
        print(f"■ aborted: {e}")
        return 1
    finally:
        a.safety.stop()
    if not args.no_observe:
        _print_observation(cfg, p=a.perc if ok else None, ocr_mode=ocr_mode,
                           out_path=Path(args.out) if args.out else None)
    return 0 if ok else 1


def cmd_locate(args, cfg, agent=None) -> int:
    from .grounding import Grounder, Perception
    from .plan import Step
    if args.delay:
        print(f"switch to the target window... ({args.delay}s)")
        time.sleep(args.delay)
    t = time.monotonic()
    p = Perception(cfg).prefetch()
    t_cap = (time.monotonic() - t) * 1000
    step = Step("click", label=args.label, target=args.target, role=args.role)
    hit = Grounder(cfg).locate(step, p)
    print(f"capture {t_cap:.0f} ms | perception {p.timings}")
    if not hit:
        print("NOT FOUND")
        return 1
    print(f"hit ({hit.x:.0f},{hit.y:.0f}) via {hit.source} conf={hit.conf:.2f} in {hit.ms:.0f} ms  {hit.detail}")
    if args.move or args.click:
        from .actions import Input
        inp = Input(cfg.click_hold_ms)
        inp.click(hit.x, hit.y) if args.click else inp.move(hit.x, hit.y)
    return 0


def cmd_run(args, cfg, agent=None) -> int:
    from .agent import Agent
    params = dict(kv.split("=", 1) for kv in args.param or [])
    if args.yes_dangerous:
        cfg.confirm_dangerous = False
    if args.delay:
        print(f"starting in {args.delay}s — focus the target app ...")
        time.sleep(args.delay)
    steps = _load_steps(args.steps) if args.steps else None
    a = agent or Agent(cfg)
    a.configure(cfg)
    return 0 if a.run(args.task, params, use_skills=not args.no_skills, steps=steps) else 1


def cmd_replay(args, cfg, agent=None) -> int:
    from .agent import Agent
    from .skills import normalize_task
    params = dict(kv.split("=", 1) for kv in args.param or [])
    if args.yes_dangerous:
        cfg.confirm_dangerous = False
    if args.delay:
        time.sleep(args.delay)
    a = agent or Agent(cfg)
    a.configure(cfg)
    p = a.observe(fresh=True)
    sk = a.skills.find_for_task(normalize_task(args.task, params), p.info.get("bundle", ""))
    if sk is None:
        print("L0_MISS")
        return 2
    ok = a.run(args.task, params, use_skills=True, replay_only=True)
    if not args.no_observe:
        _print_observation(cfg, p=a.perc if ok else None, ocr_mode="auto")
    return 0 if ok else 1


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
        ok = _ensure_daemon()
        print("daemon running" if ok else "failed to start daemon")
        return 0 if ok else 1
    if args.action == "stop":
        if not sp.exists():
            print("daemon not running")
            return 0
        try:
            _rpc("stop", timeout=1.0)
            print("stopped")
        except Exception:
            sp.unlink(missing_ok=True)
            print("cleaned stale socket")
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


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser("fastcua", description="Fast tiered computer-use agent for macOS")
    ap.add_argument("--no-daemon", action="store_true", help="run directly in this process without the background daemon")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("doctor", help="check permissions + benchmark perception latency")
    d.add_argument("--prompt", action="store_true", help="trigger the macOS permission prompts")
    d.add_argument("--models", action="store_true", help="also benchmark the grounder endpoint")

    o = sub.add_parser("observe", help="capture active window + AX tree + optional OCR + screenshot")
    o.add_argument("--ocr", action="store_true", help="always run accurate Vision OCR")
    o.add_argument("--ocr-fast", action="store_true", help="run fast ASCII/EN Vision OCR (~30ms)")
    o.add_argument("--no-ocr", action="store_true", help="skip OCR even if AX tree is sparse")
    o.add_argument("--full", action="store_true", help="capture whole virtual screen")
    o.add_argument("--out", help="screenshot output path (default ~/.fastcua/tmp/observe.jpg)")
    o.add_argument("--delay", type=float, default=0)

    a = sub.add_parser("act", help="execute semantic step(s) JSON via L1 grounding, then observe")
    a.add_argument("steps", help="JSON step/list, @file.json, or - for stdin")
    a.add_argument("--skill", help="save successful sequence as an L0 skill under this task name")
    a.add_argument("--param", "-p", action="append", help="name=value for --skill parameterization")
    a.add_argument("--ocr", action="store_true")
    a.add_argument("--ocr-fast", action="store_true")
    a.add_argument("--no-ocr", action="store_true")
    a.add_argument("--no-observe", action="store_true")
    a.add_argument("--out")
    a.add_argument("--delay", type=float, default=0)
    a.add_argument("--yes-dangerous", action="store_true")

    l = sub.add_parser("locate", help="debug L1 grounding for one element")
    l.add_argument("label", nargs="?")
    l.add_argument("--target")
    l.add_argument("--role")
    l.add_argument("--delay", type=float, default=0)
    l.add_argument("--move", action="store_true")
    l.add_argument("--click", action="store_true")

    r = sub.add_parser("run", help="run a task (L0 replay -> --steps or L2 planner)")
    r.add_argument("task")
    r.add_argument("--param", "-p", action="append", help="name=value (makes the cached skill reusable)")
    r.add_argument("--steps", help="optional JSON step list (runs without L2 planner and caches L0)")
    r.add_argument("--delay", type=float, default=0)
    r.add_argument("--no-skills", action="store_true")
    r.add_argument("--yes-dangerous", action="store_true")

    rp = sub.add_parser("replay", help="replay an L0 cached skill only (exit 2 on miss)")
    rp.add_argument("task")
    rp.add_argument("--param", "-p", action="append")
    rp.add_argument("--delay", type=float, default=0)
    rp.add_argument("--no-observe", action="store_true")
    rp.add_argument("--yes-dangerous", action="store_true")

    s = sub.add_parser("skills", help="manage L0 cached skills")
    s.add_argument("action", choices=["list", "clear", "rm"])
    s.add_argument("key", nargs="?")

    dm = sub.add_parser("daemon", help="manage the warm background daemon")
    dm.add_argument("action", choices=["start", "stop", "status"])
    return ap


def dispatch(argv=None, cfg=None, agent=None) -> int:
    from .config import Config
    args = _build_parser().parse_args(argv)
    if args.cmd == "daemon":
        return cmd_daemon(args)
    cfg = cfg or Config()
    return {
        "doctor": cmd_doctor, "observe": cmd_observe, "act": cmd_act,
        "locate": cmd_locate, "run": cmd_run, "replay": cmd_replay, "skills": cmd_skills,
    }[args.cmd](args, cfg, agent)


_DAEMON_CMDS = {"observe", "act", "locate", "run", "replay"}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = _build_parser().parse_args(argv)
    if args.cmd == "daemon":
        return cmd_daemon(args)
    use_daemon = (
        args.cmd in _DAEMON_CMDS
        and not args.no_daemon
        and os.environ.get("FASTCUA_NO_DAEMON") != "1"
        and not (args.cmd in ("act", "run") and getattr(args, "steps", None) == "-")
    )
    if use_daemon and _ensure_daemon():
        env = {k: v for k, v in os.environ.items() if k.startswith(("FASTCUA_", "OPENAI_"))}
        try:
            resp = _rpc("cli", {"argv": argv, "env": env, "cwd": os.getcwd()}, timeout=180.0)
            out = resp.get("out", "")
            if out:
                sys.stdout.write(out)
                sys.stdout.flush()
            return int(resp.get("code", 0))
        except Exception:
            pass  # fall back to local execution cleanly
    return dispatch(argv)


if __name__ == "__main__":
    sys.exit(main())
