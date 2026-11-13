"""fastcua CLI: doctor | run | locate | skills"""
from __future__ import annotations

import argparse
import statistics
import sys
import time

from .config import Config


def _bench(fn, n=10):
    ts = []
    out = None
    for _ in range(n):
        t = time.monotonic()
        out = fn()
        ts.append((time.monotonic() - t) * 1000)
    return statistics.median(ts), out


def cmd_doctor(args, cfg: Config) -> int:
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
        ms, nodes = _bench(lambda: ax.snapshot(info.get("pid"), include_menubar=True,
                                               max_nodes=cfg.ax_max_nodes, time_budget_s=2.0), 3)
        print(f"  AX snapshot            : {ms:6.1f} ms  ({len(nodes)} nodes)")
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


def cmd_locate(args, cfg: Config) -> int:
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


def cmd_run(args, cfg: Config) -> int:
    from .agent import Agent
    params = dict(kv.split("=", 1) for kv in args.param or [])
    if args.yes_dangerous:
        cfg.confirm_dangerous = False
    if args.delay:
        print(f"starting in {args.delay}s — focus the target app ...")
        time.sleep(args.delay)
    return 0 if Agent(cfg).run(args.task, params, use_skills=not args.no_skills) else 1


def cmd_skills(args, cfg: Config) -> int:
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("fastcua", description="Fast tiered computer-use agent for macOS")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("doctor", help="check permissions + benchmark perception latency")
    d.add_argument("--prompt", action="store_true", help="trigger the macOS permission prompts")
    d.add_argument("--models", action="store_true", help="also benchmark the grounder endpoint")
    l = sub.add_parser("locate", help="debug L1 grounding for one element")
    l.add_argument("label", nargs="?")
    l.add_argument("--target")
    l.add_argument("--role")
    l.add_argument("--delay", type=float, default=0)
    l.add_argument("--move", action="store_true")
    l.add_argument("--click", action="store_true")
    r = sub.add_parser("run", help="run a task")
    r.add_argument("task")
    r.add_argument("--param", "-p", action="append", help="name=value (makes the cached skill reusable)")
    r.add_argument("--delay", type=float, default=0)
    r.add_argument("--no-skills", action="store_true")
    r.add_argument("--yes-dangerous", action="store_true")
    s = sub.add_parser("skills", help="manage L0 cached skills")
    s.add_argument("action", choices=["list", "clear", "rm"])
    s.add_argument("key", nargs="?")
    args = ap.parse_args(argv)
    cfg = Config()
    return {"doctor": cmd_doctor, "locate": cmd_locate, "run": cmd_run, "skills": cmd_skills}[args.cmd](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
