"""Main control loop: L0 skill replay → L1 grounding → L2 planning, with verification at every step."""
from __future__ import annotations

import inspect
import math
import re
import subprocess
import time
from dataclasses import dataclass, field

from . import ax
from .actions import Input
from .capture import (
    ScreenLockedError,
    capture,
    capture_fast_thumb,
    frontmost_window,
    monitors,
    start_sck,
    virtual_screen,
)
from .config import Config
from .geometry import Frame, Rect, parse_roi
from . import cdp, scripting
from .grounding import Grounder, Hit, Perception
from .plan import Planner, Step
from .safety import Aborted, Safety, looks_dangerous, looks_dangerous_applescript, looks_dangerous_shell
from .skills import (
    Anchor,
    Skill,
    SkillStep,
    SkillStore,
    fill,
    fill_anchor,
    normalize_task,
    templatize,
    templatize_anchor,
)
from .stability import diff, thumb, wait_change_and_settle
from .telemetry import RunLog

_ORIG_CAPTURE = capture

PRESSABLE = {"AXButton", "AXMenuItem", "AXMenuBarItem", "AXCheckBox", "AXRadioButton", "AXPopUpButton",
             "AXLink", "AXTab", "AXTabButton", "AXDisclosureTriangle", "AXMenuButton", "AXSegment"}
# AXValue writes may not fire JS/framework input events in web/electron/IM fields -> use real typing there
NO_AX_VALUE_BUNDLES = (
    "com.google.Chrome", "com.apple.Safari", "org.mozilla.firefox", "com.microsoft.edgemac",
    "com.tinyspeck.slackmacgap", "com.microsoft.VSCode", "com.electron",
    "com.tencent.xinWeChat", "com.bytedance.lark", "com.alibaba.DingTalkMac",
    "notion.id", "company.thebrowser.Browser", "com.brave.Browser",
    "ru.keepcoder.Telegram", "com.hnc.Discord", "com.todesktop.",
)


@dataclass
class StepResult:
    ok: bool
    step: Step
    msg: str = ""
    hit: Hit | None = None
    method: str = ""
    timings: dict = field(default_factory=dict)
    before: Perception | None = None
    anchor: Anchor | None = None


def _monitor_for(r: Rect) -> Rect:
    for m in monitors():
        if m.contains(r.cx, r.cy):
            return m
    return virtual_screen()


def _frontmost() -> tuple[str, str]:
    _, info = frontmost_window()
    return info.get("app", ""), info.get("bundle", "")


def _matches_app(name: str, app: str, bundle: str) -> bool:
    q = name.lower().replace(".app", "").strip()
    return bool(q and (q in app.lower() or q in bundle.lower()))


def _safe_float(val, default: float, lo: float = 0.0, hi: float = 30.0) -> float:
    if val is None or val == "":
        return default
    try:
        x = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(x):
        return default
    return max(lo, min(x, hi))


def _pid_has_visible_window(pid: int) -> bool:
    import Quartz
    wins = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
        Quartz.kCGNullWindowID,
    ) or []
    for w in wins:
        if int(w.get("kCGWindowOwnerPID") or 0) != pid:
            continue
        if int(w.get("kCGWindowLayer", 0)) not in (0, 3, 8):
            continue
        if float(w.get("kCGWindowAlpha", 1.0)) <= 0:
            continue
        b = w.get("kCGWindowBounds") or {}
        if float(b.get("Width", 0)) >= 40 and float(b.get("Height", 0)) >= 40:
            return True
    return False


def _activate_running_app(name: str, *, require_window: bool = False) -> int | None:
    """Fast in-process activator for already-running apps matched by process/bundle/window title."""
    q = name.lower().replace(".app", "").strip()
    if not q:
        return None
    import Quartz
    from AppKit import NSApplicationActivateIgnoringOtherApps, NSRunningApplication, NSWorkspace

    apps = NSWorkspace.sharedWorkspace().runningApplications() or []
    best_pid: int | None = None
    best_score = -1
    for ra in apps:
        bundle = str(ra.bundleIdentifier() or "")
        if bundle == "com.apple.loginwindow":
            continue
        try:
            pol = int(ra.activationPolicy())
        except Exception:
            pol = 0
        if pol == 2:
            continue
        pol_bonus = 100 if pol == 0 else 20
        loc = str(ra.localizedName() or "")
        exe = ""
        try:
            u = ra.executableURL()
            exe = str(u.lastPathComponent() or "") if u else ""
        except Exception:
            pass
        for txt, bonus in ((loc, 3), (bundle, 2), (exe, 1)):
            low = txt.lower()
            if not low:
                continue
            if low == q:
                sc = 10 + bonus + pol_bonus
            elif q in low:
                sc = 5 + bonus + pol_bonus
            else:
                continue
            if sc > best_score:
                best_score = sc
                best_pid = int(ra.processIdentifier())

    if best_pid is None:
        wins = Quartz.CGWindowListCopyWindowInfo(
            Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
            Quartz.kCGNullWindowID,
        ) or []
        for w in wins:
            if int(w.get("kCGWindowLayer", 0)) not in (0, 3, 8):
                continue
            owner = str(w.get("kCGWindowOwnerName") or "").lower()
            title = str(w.get("kCGWindowName") or "").lower()
            if q == owner or q == title or q in owner or q in title:
                pid = int(w.get("kCGWindowOwnerPID") or 0)
                if pid > 0:
                    best_pid = pid
                    break

    if best_pid is None:
        return None
    if require_window and not _pid_has_visible_window(best_pid):
        return None
    ra = NSRunningApplication.runningApplicationWithProcessIdentifier_(best_pid)
    if ra is None:
        return None
    ra.activateWithOptions_(NSApplicationActivateIgnoringOtherApps)
    if ax.is_trusted():
        try:
            import ApplicationServices as AS
            app_el = ax.app_element(best_pid)
            win = ax._attr(app_el, "AXFocusedWindow")
            if win is None:
                wins_ax = ax._attr(app_el, "AXWindows")
                win = wins_ax[0] if isinstance(wins_ax, (list, tuple)) and wins_ax else None
            if win is not None:
                AS.AXUIElementPerformAction(win, "AXRaise")
        except Exception:
            pass
    return best_pid


class Agent:
    def __init__(self, cfg: Config | None = None, verbose: bool = True, warmup: bool = False):
        self.cfg = cfg or Config()
        c = self.cfg
        self.safety = Safety(c.failsafe_corner, c.pause_on_user_input, c.confirm_dangerous)
        self.input = Input(c.click_hold_ms, on_inject=self.safety.note_inject)
        self.grounder = Grounder(c)
        self.planner = Planner(
            c.planner, c.planner_max_side,
            mode=c.planner_mode, max_vision_turns=c.max_vision_turns,
            allow_shell=c.allow_shell, allow_applescript=c.auto_script,
        )
        self.skills = SkillStore(c.skills_dir)
        self.perc: Perception | None = None
        self._last_obs_lines: dict[str, list[str]] | None = None
        self.last_summary: str = ""
        self.verbose = verbose
        self.log: RunLog | None = None
        if warmup:
            self._warmup()

    def configure(self, cfg: Config) -> None:
        """Update config (e.g. per-request env overrides in daemon) without losing safety._last_inject."""
        self.cfg = cfg
        self.safety.failsafe_corner = cfg.failsafe_corner
        self.safety.pause_on_user_input = cfg.pause_on_user_input
        self.safety.confirm_dangerous = cfg.confirm_dangerous
        self.input.hold = cfg.click_hold_ms / 1000
        self.grounder = Grounder(cfg)
        self.planner = Planner(
            cfg.planner, cfg.planner_max_side,
            mode=cfg.planner_mode, max_vision_turns=cfg.max_vision_turns,
            allow_shell=cfg.allow_shell, allow_applescript=cfg.auto_script,
        )
        self.skills = SkillStore(cfg.skills_dir)

    def _warmup(self) -> None:
        """Initialize PyObjC lazy bridges on main thread, then warm SCStream + Vision OCR in background."""
        import AppKit  # noqa: F401
        import Foundation  # noqa: F401
        import Quartz  # noqa: F401
        import Vision  # noqa: F401
        import numpy as np
        from . import ocr
        from .geometry import Frame
        from .grounding import _ocr_pool
        ax.is_trusted()
        if self.cfg.use_native and self.cfg.use_sck:
            try:
                start_sck(30)
            except Exception:
                pass
        dummy = Frame(np.full((64, 256, 3), 255, np.uint8), 0, 0, 1.0)
        _ocr_pool.submit(lambda: ocr.recognize(dummy, ("en-US",), False))
        _ocr_pool.submit(lambda: ocr.recognize(dummy, self.cfg.ocr_languages, True))

    def say(self, *a):
        if self.verbose:
            print(*a, flush=True)

    def try_reuse_perc(self, max_age_s: float | None = None) -> bool:
        """Reuse cached Perception across daemon/MCP calls if still fresh and same frontmost window."""
        p = self.perc
        if p is None:
            return False
        ttl = self.cfg.daemon_perc_ttl_s if max_age_s is None else max_age_s
        if (time.monotonic() - p.created_at) > ttl:
            self.perc = None
            return False
        try:
            cur_rect, cur_info = frontmost_window()
        except Exception:
            self.perc = None
            return False
        old_pid = p.info.get("pid")
        cur_pid = cur_info.get("pid")
        if not old_pid or old_pid != cur_pid:
            self.perc = None
            return False
        if cur_info.get("window_title", "") != p.info.get("window_title", ""):
            self.perc = None
            return False
        if cur_rect is not None:
            old_r = p.screen_rect
            if (abs(cur_rect.x - old_r.x) > 2 or abs(cur_rect.y - old_r.y) > 2
                    or abs(cur_rect.w - old_r.w) > 2 or abs(cur_rect.h - old_r.h) > 2):
                self.perc = None
                return False
        return True

    def observe(self, fresh: bool = False, ax_on: bool = True, ocr_on: bool = False,
                ocr_accurate: bool | None = None, *, capture_frame: bool = True) -> Perception:
        if fresh or self.perc is None:
            self.perc = Perception(self.cfg, capture_frame=capture_frame).prefetch(ax_on=ax_on, ocr_on=False)
            if ocr_on:
                self.perc.ocr_future(accurate=ocr_accurate)
        else:
            if ax_on:
                self.perc.ax_future()
            if ocr_on:
                self.perc.ocr_future(accurate=ocr_accurate)
        return self.perc

    def _reuse_or_observe(self, wr_frame: Frame | None, region: Rect | None,
                          *, ax_on: bool, ocr_on: bool, ocr_accurate: bool | None) -> Perception:
        if wr_frame is not None and region is not None:
            cur_rect, cur_info = frontmost_window()
            if (cur_rect is not None
                    and abs(cur_rect.x - region.x) < 1 and abs(cur_rect.y - region.y) < 1
                    and abs(cur_rect.w - region.w) < 1 and abs(cur_rect.h - region.h) < 1):
                cur_info["window_rect"] = cur_rect
                p = Perception(self.cfg, frame=wr_frame, info=cur_info).prefetch(ax_on=ax_on, ocr_on=False)
                if ocr_on:
                    p.ocr_future(accurate=ocr_accurate)
                self.perc = p
                return p
        return self.observe(fresh=True, ax_on=ax_on, ocr_on=ocr_on, ocr_accurate=ocr_accurate)

    def _poll_for_text(
        self,
        val: str,
        appear: bool,
        timeout_s: float,
        *,
        initial: Perception | None = None,
        ax_on: bool = True,
        skip_initial: bool = False,
        ax_fast_first: bool = False,
    ) -> tuple[bool, Perception]:
        from . import ocr
        t0 = time.monotonic()
        deadline = t0 + max(0.05, min(timeout_s, 30.0))
        prev_ocr_t = thumb(initial.frame) if (skip_initial and initial is not None and initial.has_frame) else None
        last_ocr_found = False
        cur = None if skip_initial else initial
        if skip_initial:
            time.sleep(0.02 if ax_fast_first else 0.06)
        ax_trusted = ax.is_trusted()
        while True:
            ax_only_turn = ax_fast_first and ax_trusted and (time.monotonic() - t0) < min(0.12, timeout_s * 0.6)
            if cur is None:
                cur = Perception(self.cfg, capture_frame=(not ax_only_turn)).prefetch(ax_on=ax_on, ocr_on=False)
            found = cur.has_text(val, allow_ocr=False)
            if not found:
                # If AX is sparse (<6 nodes) or we passed the fast AX window, fall back to Vision OCR
                if ax_only_turn and len(cur.ax_nodes()) >= 6:
                    if (found if appear else not found):
                        return True, cur
                    if time.monotonic() >= deadline:
                        return False, cur
                    time.sleep(0.015)
                    cur = None
                    continue
                cur_t = thumb(cur.frame)
                if prev_ocr_t is None or diff(prev_ocr_t, cur_t) > self.cfg.diff_threshold:
                    need_acc = self.cfg.ocr_accurate or not val.isascii()
                    last_ocr_found = ocr.contains_text(cur.ocr_lines(accurate=need_acc), val)
                    prev_ocr_t = cur_t
                found = last_ocr_found
            if (found if appear else not found):
                return True, cur
            if time.monotonic() >= deadline:
                return False, cur
            time.sleep(0.025 if ax_fast_first else 0.06)
            cur = None

    # ------------------------------------------------------------------ step execution
    def execute(self, step: Step, anchor: Anchor | None = None, *,
                prefetch_next: bool = True, prefetch_ocr: bool = False,
                ocr_accurate: bool | None = None) -> StepResult:
        t_all = time.monotonic()
        tm: dict[str, float] = {}
        need_window = not (step.action in ("shell", "applescript", "cdp") and not step.app)
        pre_rect, pre_info = frontmost_window() if need_window else (None, {})
        pre_app, pre_bundle = pre_info.get("app", ""), pre_info.get("bundle", "")
        paused = self.safety.check()
        if paused and step.action != "open_app":
            cur_app, cur_bundle = _frontmost()
            if pre_bundle and cur_bundle and cur_bundle != pre_bundle:
                res = StepResult(False, step, f"focus changed ({pre_app} -> {cur_app}) during user pause")
                self._report(res)
                return res
        else:
            cur_app, cur_bundle = pre_app, pre_bundle
        if step.app and step.action != "open_app":
            if not _matches_app(step.app, cur_app, cur_bundle):
                res = StepResult(False, step, f"expected app {step.app!r}, got {cur_app!r}")
                self._report(res)
                return res
        is_trusted_auto_shell = (
            step.action == "shell"
            and self.cfg.auto_script
            and (step.reason or "").startswith("auto-script:")
        )
        if step.action == "shell" and not (self.cfg.allow_shell or is_trusted_auto_shell):
            res = StepResult(False, step, "shell action disabled (enable via FASTCUA_ALLOW_SHELL=1 or --allow-shell)")
            self._report(res)
            return res
        if step.action == "applescript":
            if not self.cfg.auto_script:
                res = StepResult(False, step, "applescript action disabled (enable FASTCUA_AUTO_SCRIPT=1)")
                self._report(res)
                return res
            if not self.cfg.allow_shell and re.search(r"\bdo\s+shell\s+script\b", step.text or "", re.I):
                res = StepResult(False, step, "AppleScript 'do shell script' blocked while allow_shell=False")
                self._report(res)
                return res
        flagged = step.dangerous or (
            step.action == "shell" and looks_dangerous_shell(step.text)
        ) or (
            step.action == "applescript" and looks_dangerous_applescript(step.text)
        ) or (
            step.action in ("click", "double_click", "triple_click", "right_click", "drag")
            and (
                looks_dangerous(step.label, step.target, step.to_label, step.to_target, bundle=cur_bundle)
                or (step.action == "drag" and any(
                    t and re.search(r"废纸篓|\btrash\b", t, re.I) for t in (step.to_label, step.to_target)
                ))
            )
        )
        if not self.safety.approve(step.describe(), flagged):
            res = StepResult(False, step, "rejected by user (pass --yes-dangerous if non-interactive)")
            self._report(res)
            return res

        if step.action == "shell":
            t0 = time.monotonic()
            cmd_str = (step.text or "").strip()
            if not cmd_str:
                res = StepResult(False, step, "shell requires non-empty command in text")
                self._report(res)
                return res
            try:
                proc = subprocess.run(cmd_str, shell=True, capture_output=True, text=True, timeout=15)
                out_txt = ((proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")).strip()
                if len(out_txt) > 800:
                    out_txt = out_txt[:800] + "...(truncated)"
                ok_sh = proc.returncode == 0
                msg = out_txt or ("ok" if ok_sh else f"exit {proc.returncode}")
            except Exception as e:
                ok_sh, msg = False, f"shell error: {e}"
            tm["act_ms"] = (time.monotonic() - t0) * 1000
            tm["total_ms"] = (time.monotonic() - t_all) * 1000
            self.perc = None
            res = StepResult(ok_sh, step, msg, None, "shell", tm, None)
            self._report(res)
            return res

        if step.action == "applescript":
            t0 = time.monotonic()
            ok_as, msg = scripting.run_applescript(step.text or "")
            tm["act_ms"] = (time.monotonic() - t0) * 1000
            tm["total_ms"] = (time.monotonic() - t_all) * 1000
            self.perc = None
            res = StepResult(ok_as, step, msg, None, "applescript", tm, None)
            self._report(res)
            return res

        if step.action == "cdp":
            t0 = time.monotonic()
            try:
                spec = cdp.parse_cdp_command(step.text or "")
            except Exception as e:
                res = StepResult(False, step, f"invalid cdp spec: {e}")
                self._report(res)
                return res
            op = str(spec.get("op", "dom"))
            payload = str(spec.get("expression") or spec.get("url") or "")
            if not self.safety.approve(step.describe(), step.dangerous or cdp.looks_dangerous_cdp(op, payload)):
                res = StepResult(False, step, "rejected by user (pass --yes-dangerous if non-interactive)")
                self._report(res)
                return res
            ok_cdp, msg = cdp.run_cdp(
                op,
                selector=str(spec.get("selector") or ""),
                text=str(spec.get("text") or step.label or ""),
                value=str(spec.get("value") or ""),
                url=str(spec.get("url") or step.url or ""),
                expression=str(spec.get("expression") or ""),
                port=spec.get("port"),
                tab_index=int(spec.get("tab_index", 0)),
            )
            tm["act_ms"] = (time.monotonic() - t0) * 1000
            tm["total_ms"] = (time.monotonic() - t_all) * 1000
            self.perc = None
            res = StepResult(ok_cdp, step, msg, None, "cdp", tm, None)
            self._report(res)
            return res

        exp = step.expect if isinstance(step.expect, dict) else {}
        exp_type = exp.get("type", "changes")
        # Already frontmost with a visible window and no URL to open -> fast no-op
        if (step.action == "open_app" and not step.url and not paused and pre_rect is not None
                and _matches_app(step.text or "", cur_app, cur_bundle)):
            if prefetch_next or prefetch_ocr:
                self.observe(fresh=(self.perc is None), ax_on=prefetch_next, ocr_on=prefetch_ocr, ocr_accurate=ocr_accurate)
            tm["act_ms"] = 0.0
            tm["settle_ms"] = 0.0
            tm["verify_ms"] = 0.0
            tm["total_ms"] = (time.monotonic() - t_all) * 1000
            last = StepResult(True, step, "already frontmost", None, "open-app-noop", tm, self.perc)
            self._report(last)
            return last

        attempts = 1 if step.action == "wait_for" else (1 + self.cfg.max_step_retries)
        force_mouse = False
        last = StepResult(False, step, "not executed")
        need_before = (
            step.needs_target
            or step.action == "scroll"
            or (step.action not in ("open_app", "wait", "wait_for") and exp_type != "none")
        )
        need_baseline = (
            step.action not in ("open_app", "wait", "wait_for")
            and exp_type not in ("none", "text_appears", "text_disappears")
        )
        for attempt in range(attempts):
            if step.action in ("open_app", "wait_for"):
                p = self.perc
                baseline = None
                region = virtual_screen()
            elif not need_before:
                p = self.perc
                baseline = None
                region = None
            else:
                # Skip eager screen capture when we don't need a frame-diff baseline and AX/direct coords can resolve it
                ax_only_before = (
                    not need_baseline
                    and (
                        (step.xy is not None)
                        or (step.rel is not None)
                        or (step.action == "scroll" and not step.needs_target)
                        or (ax.is_trusted() and bool(step.label or step.som is not None or (anchor and anchor.ax_sig)))
                    )
                )
                p = self.observe(fresh=attempt > 0, ax_on=step.needs_target, capture_frame=(not ax_only_before))
                region = p.screen_rect
                baseline = thumb(p.frame) if need_baseline else None
            hit = None
            if step.needs_target:
                t0 = time.monotonic()
                if anchor is not None and attempt == 0:
                    hit = self.skills.locate(anchor, step, p)
                if hit is None:
                    hit = self.grounder.locate(step, p)
                if hit is None and attempt == 0:
                    p = self.observe(fresh=True, ax_on=True, capture_frame=True)  # screen may have been stale
                    hit = self.grounder.locate(step, p)
                    region = p.screen_rect
                    baseline = thumb(p.frame) if need_baseline else None
                tm["locate_ms"] = (time.monotonic() - t0) * 1000
                if hit is None:
                    tm["total_ms"] = (time.monotonic() - t_all) * 1000
                    last = StepResult(False, step, "target not found", timings=tm, before=p)
                    continue
                if not virtual_screen().contains(hit.x, hit.y):
                    tm["total_ms"] = (time.monotonic() - t_all) * 1000
                    last = StepResult(False, step, f"target off-screen ({hit.x:.0f},{hit.y:.0f})", timings=tm, before=p)
                    continue

            t0 = time.monotonic()
            open_pid: int | None = None
            try:
                method, open_pid = self._act(step, hit, p, force_mouse)
            except (Aborted, ScreenLockedError):
                raise
            except Exception as e:
                tm["act_ms"] = (time.monotonic() - t0) * 1000
                tm["total_ms"] = (time.monotonic() - t_all) * 1000
                last = StepResult(False, step, f"action error: {e}", hit=hit, timings=tm, before=p)
                continue
            tm["act_ms"] = (time.monotonic() - t0) * 1000

            t_wait = time.monotonic()
            # ---- conditional wait ----
            if step.action == "wait_for":
                val = str(exp.get("value") or step.label or "")
                appear = exp_type != "text_disappears"
                timeout_s = _safe_float(exp.get("timeout_s") or step.text, 5.0, 0.05, 30.0)
                if val:
                    ok, after = self._poll_for_text(val, appear, timeout_s, ax_on=(prefetch_next or True), ax_fast_first=True)
                    why = "verified" if ok else f"timeout waiting for {val!r}"
                else:
                    after = self.observe(fresh=True, ax_on=prefetch_next, ocr_on=prefetch_ocr, ocr_accurate=ocr_accurate)
                    ok, why = False, "wait_for requires expect.value or label"
                if ok and prefetch_ocr:
                    after.ocr_future(accurate=ocr_accurate)
                self.perc = after
                tm["settle_ms"] = (time.monotonic() - t_wait) * 1000
                tm["verify_ms"] = 0.0
                tm["total_ms"] = (time.monotonic() - t_all) * 1000
                last = StepResult(ok, step, why, hit, method, tm, p)
                break

            # ---- fast path when expect is "none" ----
            if step.action == "open_app":
                win_rect = self._wait_app(step.text or "", target_pid=open_pid)
                if exp_type == "none":
                    time.sleep(0.03)
                    if prefetch_next or prefetch_ocr:
                        self.observe(
                            fresh=True, ax_on=prefetch_next, ocr_on=prefetch_ocr, ocr_accurate=ocr_accurate,
                            capture_frame=(prefetch_ocr or not ax.is_trusted()),
                        )
                    else:
                        self.perc = None
                    tm["settle_ms"] = (time.monotonic() - t_wait) * 1000
                    tm["verify_ms"] = 0.0
                    tm["total_ms"] = (time.monotonic() - t_all) * 1000
                    last = StepResult(True, step, "ok", hit, method, tm, p)
                    break
                region = win_rect.intersect(virtual_screen()) or win_rect
            elif exp_type == "none":
                if step.action != "wait":
                    time.sleep(0.015 if (prefetch_next or prefetch_ocr) else 0.01)
                if prefetch_next or prefetch_ocr:
                    self.observe(
                        fresh=True, ax_on=prefetch_next, ocr_on=prefetch_ocr, ocr_accurate=ocr_accurate,
                        capture_frame=(prefetch_ocr or not ax.is_trusted()),
                    )
                else:
                    self.perc = None
                tm["settle_ms"] = (time.monotonic() - t_wait) * 1000
                tm["verify_ms"] = 0.0
                tm["total_ms"] = (time.monotonic() - t_all) * 1000
                last = StepResult(True, step, "ok", hit, method, tm, p)
                break

            # ---- fast direct text verification (skips 120ms frame-settle wait!) ----
            if exp_type in ("text_appears", "text_disappears") and str(exp.get("value") or ""):
                val = str(exp.get("value") or "")
                appear = exp_type == "text_appears"
                default_to = max(self.cfg.max_settle_s, 1.2)
                timeout_s = _safe_float(exp.get("timeout_s"), default_to, 0.05, 30.0)
                ok, after = self._poll_for_text(
                    val, appear, timeout_s,
                    ax_on=(prefetch_next or True),
                    ax_fast_first=True,
                )
                if ok and prefetch_ocr:
                    after.ocr_future(accurate=ocr_accurate)
                self.perc = after
                tm["settle_ms"] = 0.0
                tm["verify_ms"] = (time.monotonic() - t_wait) * 1000
                tm["total_ms"] = (time.monotonic() - t_all) * 1000
                why = "verified" if ok else (f"expected text {val!r} not found" if appear else f"text {val!r} still present")
                last = StepResult(ok, step, why, hit, method, tm, p)
                if ok:
                    break
                if method == "ax-press":
                    force_mouse = True
                    continue
                break

            # ---- wait: frame diff instead of sleep (with caret mask + zero-copy fast_thumb) ----
            masks: list[Rect] | None = None
            if step.action not in ("type", "open_app") and ax.is_trusted():
                f_rect, f_role = ax.focused_rect()
                if f_rect is not None and f_role in ax.TEXT_ROLES:
                    if hit is None or not f_rect.contains(hit.x, hit.y):
                        masks = [f_rect]
            use_fast_thumb = (capture is _ORIG_CAPTURE and region is not None)
            wr = wait_change_and_settle(
                lambda: capture(region), baseline,
                change_timeout_s=self.cfg.change_timeout_s,
                settle_ms=self.cfg.settle_ms, poll_ms=self.cfg.poll_ms, threshold=self.cfg.diff_threshold,
                max_total_s=self.cfg.open_app_max_settle_s if step.action == "open_app" else self.cfg.max_settle_s,
                masks=masks,
                fast_thumb=(lambda reg=region, ms=masks: capture_fast_thumb(reg, masks=ms)) if use_fast_thumb else None,
            )
            tm["settle_ms"] = (time.monotonic() - t_wait) * 1000

            # ---- verify postcondition (reuse settled frame when window unchanged!) ----
            t0 = time.monotonic()
            need_text = exp_type in ("text_appears", "text_disappears")
            after = self._reuse_or_observe(
                wr.frame, region,
                ax_on=(prefetch_next or need_text),
                ocr_on=prefetch_ocr,
                ocr_accurate=ocr_accurate,
            )
            ok, why = self._verify(step, wr.changed, after, target_pid=open_pid)
            tm["verify_ms"] = (time.monotonic() - t0) * 1000
            tm["total_ms"] = (time.monotonic() - t_all) * 1000
            last = StepResult(ok, step, why, hit, method, tm, p)
            if ok:
                break
            if wr.changed:
                break  # something happened; blind retry could double-trigger -> let the planner decide
            if method == "ax-press":
                force_mouse = True  # AX action silently ignored -> fall back to a real click
        self._report(last)
        return last

    def _drag_dest(self, step: Step, hit: Hit, p: Perception) -> tuple[float, float]:
        sr = p.screen_rect
        if step.to_xy and len(step.to_xy) >= 2:
            return float(step.to_xy[0]), float(step.to_xy[1])
        if step.to_rel and len(step.to_rel) >= 2:
            return sr.x + float(step.to_rel[0]) * sr.w, sr.y + float(step.to_rel[1]) * sr.h
        if step.to_label or step.to_target or step.to_som is not None:
            dst = Step("click", label=step.to_label, target=step.to_target, som=step.to_som)
            dst_hit = self.grounder.locate(dst, p)
            if dst_hit is None:
                raise ValueError(f"drag destination not found ({step.to_label or step.to_target or f'#{step.to_som}'})")
            return dst_hit.x, dst_hit.y
        if step.dx is not None or step.dy is not None:
            return hit.x + float(step.dx or 0.0), hit.y + float(step.dy or 0.0)
        raise ValueError("drag requires to_xy, to_rel, to_label, to_target, to_som, or dx/dy")

    def _act(self, step: Step, hit: Hit | None, p: Perception | None, force_mouse: bool) -> tuple[str, int | None]:
        a = step.action
        bundle = p.info.get("bundle", "") if p else ""
        if a in ("click", "double_click", "triple_click", "right_click"):
            n = hit.node if hit else None
            if (a == "click" and not force_mouse and self.cfg.prefer_ax_actions and n is not None
                    and n.role in PRESSABLE and "AXPress" in ax.actions_of(n) and ax.press(n)):
                self.safety.note_inject()
                return "ax-press", None
            self.safety.check()
            count = {"double_click": 2, "triple_click": 3}.get(a, 1)
            btn = "right" if a == "right_click" else "left"
            self.input.click(hit.x, hit.y, btn, count)
            return "mouse", None
        if a == "move":
            self.safety.check()
            self.input.move(hit.x, hit.y)
            return "move", None
        if a == "drag":
            x2, y2 = self._drag_dest(step, hit, p)
            if not virtual_screen().contains(x2, y2):
                raise ValueError(f"drag destination off-screen ({x2:.0f},{y2:.0f})")
            self.safety.check()
            self.input.drag(hit.x, hit.y, x2, y2, duration_ms=step.duration_ms)
            return "drag", None
        if a == "type":
            text = step.text or ""
            if hit is not None:
                n = hit.node
                if (step.replace and self.cfg.prefer_ax_actions and n is not None and n.is_text_input
                        and not bundle.startswith(NO_AX_VALUE_BUNDLES)):
                    if ax.set_value(n, text) and ax.get_value_str(n) == text:
                        ax.focus(n)
                        self.safety.note_inject()
                        return "ax-value", None
                self.safety.check()
                self.input.click(hit.x, hit.y)
                time.sleep(0.025)  # let focus land
            if step.replace:
                self.input.hotkey("cmd", "a")
                time.sleep(0.02)  # let Cmd+A settle before first typed/pasted char
            return "type-" + self.input.type_text(text, self.cfg.paste_threshold_chars), None
        if a == "hotkey":
            self.input.hotkey(*step.keys)
            return "hotkey", None
        if a == "scroll":
            if hit is not None:
                x, y = hit.x, hit.y
            else:
                x, y = p.screen_rect.center
            dx = int(step.scroll_x if step.scroll_x else (step.dx or 0))
            self.input.scroll(x, y, dy=int(step.scroll), dx=dx)
            return "scroll", None
        if a == "open_app":
            name = step.text or ""
            if not step.url:
                try:
                    pid = _activate_running_app(name, require_window=True)
                except TypeError:
                    pid = _activate_running_app(name)
                if pid is not None:
                    return "activate-pid", pid
            cmd = ["open", "-a", name]
            if step.url:
                cmd.append(step.url)
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if res.returncode == 0:
                return "open-app", None
            if not step.url:
                pid = _activate_running_app(name)
                if pid is not None:
                    return "activate-pid", pid
            err = (res.stderr or res.stdout or f"exit {res.returncode}").strip()
            raise RuntimeError(f"open -a {name!r} failed: {err}")
        if a == "wait":
            time.sleep(_safe_float(step.text, 1.0, 0.0, 5.0))
            return "wait", None
        if a == "wait_for":
            return "wait-for", None
        raise ValueError(f"unsupported action {a}")

    def _wait_app(self, name: str, timeout: float = 6.0, target_pid: int | None = None) -> Rect:
        t0 = time.monotonic()
        matched_since: float | None = None
        while time.monotonic() - t0 < timeout:
            r, info = frontmost_window()
            matched = (
                (target_pid is not None and info.get("pid") == target_pid)
                or _matches_app(name, info.get("app", ""), info.get("bundle", ""))
            )
            if matched:
                if r is not None:
                    return r
                if matched_since is None:
                    matched_since = time.monotonic()
                elif time.monotonic() - matched_since >= 0.45:
                    return virtual_screen()
            else:
                matched_since = None
            time.sleep(0.015)
        r, _ = frontmost_window()
        return r or virtual_screen()

    def _verify(self, step: Step, changed: bool, after: Perception, target_pid: int | None = None) -> tuple[bool, str]:
        e = step.expect if isinstance(step.expect, dict) else {}
        typ, val = e.get("type", "changes"), str(e.get("value") or "")
        if typ == "text_appears" and val:
            if after.has_text(val):
                return True, "verified"
            timeout_s = _safe_float(e.get("timeout_s"), 0.3, 0.05, 30.0)
            ok, after2 = self._poll_for_text(val, True, timeout_s, initial=after, ax_on=True, skip_initial=True)
            self.perc = after2
            return (True, "verified (late)") if ok else (False, f"expected text {val!r} not found")
        if typ == "text_disappears" and val:
            if not after.has_text(val):
                return True, "verified"
            if e.get("timeout_s"):
                timeout_s = _safe_float(e.get("timeout_s"), 0.3, 0.05, 30.0)
                ok, after2 = self._poll_for_text(val, False, timeout_s, initial=after, ax_on=True, skip_initial=True)
                self.perc = after2
                return (True, "verified (late)") if ok else (False, f"text {val!r} still present")
            return False, f"text {val!r} still present"
        if typ == "changes":
            if step.action == "open_app" and step.text:
                app, bundle = after.info.get("app", ""), after.info.get("bundle", "")
                if not app and not bundle:
                    app, bundle = _frontmost()
                matched_pid = target_pid is not None and after.info.get("pid") == target_pid
                if not matched_pid and not _matches_app(step.text, app, bundle):
                    return False, f"expected {step.text!r} frontmost, got {app!r}"
            if changed:
                return True, "changed"
            if step.action in ("hotkey", "type", "scroll", "open_app", "wait"):
                return True, "no visible change (accepted)"
            return False, "screen did not change"
        return True, "ok"

    def _report(self, r: StepResult) -> None:
        t = r.timings
        src = f"{r.hit.source}:{r.hit.conf:.2f}" if r.hit else "-"
        parts = [f"{k[:-3]} {v:.0f}" for k, v in t.items() if k.endswith("_ms")]
        mark = "✓" if r.ok else "✗"
        timing = f"  ({', '.join(parts)} ms)" if parts else ""
        self.say(f"  {mark} {r.step.describe():<40} via {r.method or '-':<12} [{src}] {r.msg}{timing}")
        if self.log:
            shot_frame = (r.before.frame if (r.before is not None and r.before.has_frame) else None)
            self.log.log({"event": "step", "ok": r.ok, "step": r.step.to_dict(), "method": r.method, "msg": r.msg,
                          "hit": None if not r.hit else {"x": r.hit.x, "y": r.hit.y, "src": r.hit.source,
                                                           "conf": r.hit.conf, "detail": r.hit.detail},
                          "timings": t, "shot": self.log.shot(shot_frame, r.step.action)})

    # ------------------------------------------------------------------ task loop
    def run_realtime(
        self,
        task: str,
        *,
        region: Rect | None = None,
        full: bool = False,
        max_turns: int | None = None,
        wait_change_ms: float | None = None,
    ) -> bool:
        """Pure-vision high-frequency RIL loop (zero AX/OCR/settle) for Canvas, games, Aim Trainer, and unfamiliar UI."""
        from .realtime import RealtimeEngine
        eng = RealtimeEngine(self.cfg, inp=self.input, safety=self.safety, verbose=self.verbose)
        res = eng.run(task, region=region, full=full, max_turns=max_turns, wait_change_ms=wait_change_ms)
        self.last_summary = res.summary
        return res.ok

    def run(self, task: str, params: dict[str, str] | None = None, use_skills: bool = True,
            steps: list[Step] | None = None, replay_only: bool = False,
            realtime: bool = False) -> bool:
        if realtime:
            return self.run_realtime(task)
        params = params or {}
        self.log = RunLog(self.cfg.runs_dir, task, self.cfg.save_screenshots)
        hk = self.safety.start_hotkey()
        self.say(f"▶ {task}\n  safety: failsafe=top-left corner, kill hotkey={'ctrl+alt+cmd+k' if hk else 'n/a'}, Ctrl-C")
        t_start = time.monotonic()
        task_norm = normalize_task(task, params)
        history: list[str] = []
        traj: list[tuple[Step, Anchor | None, Hit | None, Perception | None]] = []
        success = False
        replay_stats = (0, 0)
        try:
            auto_route = (
                scripting.route_task(task)
                if (self.cfg.auto_script and steps is None and not replay_only)
                else None
            )
            # Lightweight bundle lookup first; avoid eager screenshot+AX when step 1 is open_app or auto-scripted
            from . import grounding as _g_mod
            match_score = 0.0
            if auto_route is not None:
                start_bundle = ""
                sk, params, match_score = self.skills.find_match(task, "", params) if use_skills else (None, params, 0.0)
            elif _g_mod.capture_active_window is _g_mod._ORIG_CAPTURE_ACTIVE_WINDOW:
                _, init_info = frontmost_window()
                start_bundle = init_info.get("bundle", "")
                sk, params, match_score = self.skills.find_match(task, start_bundle, params) if use_skills else (None, params, 0.0)
                first_is_open = (
                    (sk is not None and sk.steps and sk.steps[0].step.get("action") == "open_app")
                    or (sk is None and steps and steps[0].action == "open_app")
                )
                if not first_is_open:
                    p = self.observe(fresh=True)
                    start_bundle = p.info.get("bundle", start_bundle)
                    if sk is None and use_skills:
                        sk, params, match_score = self.skills.find_match(task, start_bundle, params)
            else:
                p = self.observe(fresh=True)
                start_bundle = p.info.get("bundle", "")
                sk, params, match_score = self.skills.find_match(task, start_bundle, params) if use_skills else (None, params, 0.0)
            if sk is not None and match_score < 1.0:
                self.say(f"🔎 L0 fuzzy/template hit ({match_score:.2f}): {sk.task!r} params={params}")
            key = SkillStore.make_key(task_norm, start_bundle)
            if sk:
                self.say(f"⚡ L0 skill hit ({len(sk.steps)} steps, {sk.successes} past successes) — replaying")
                ok, n = self._replay(sk, params, history, traj)
                replay_stats = (n, len(sk.steps))
                if ok:
                    sk.successes += 1
                    self.skills.save(sk)
                    success = True
                else:
                    sk.failures += 1
                    self.skills.save(sk)
                    history.append(f"(cached replay stopped at step {n + 1}; continue from the current screen)")
                    self.say(f"  L0 replay broke at step {n + 1}" + ("" if replay_only else " → falling back"))
            if not success and not replay_only and auto_route is not None:
                self.say(f"⚡ L0-script auto-routed [{auto_route.category}]: {auto_route.reason}")
                script_step = Step(
                    action=auto_route.kind,
                    text=auto_route.command,
                    dangerous=auto_route.dangerous,
                    reason=f"auto-script:{auto_route.category}",
                )
                r_sc = self.execute(script_step, prefetch_next=False)
                if r_sc.ok:
                    self.last_summary = r_sc.msg
                    traj.append((script_step, None, None, None))
                    success = True
                else:
                    history.append(f"[auto-script:{auto_route.category}] {script_step.describe()} -> FAILED: {r_sc.msg}")
                    self.say(f"  L0-script failed ({r_sc.msg}) → falling back to GUI")
            if not success and not replay_only:
                if steps is not None:
                    success = self._run_steps(steps, history, traj)
                else:
                    success = self._plan_loop(task, history, traj)
            fully_replayed = replay_stats[1] > 0 and replay_stats[0] == replay_stats[1]
            if success and traj and use_skills and not fully_replayed:
                self._save_skill(key, task, params, start_bundle, traj)
        except (Aborted, ScreenLockedError) as e:
            self.say(f"■ aborted: {e}")
            success = False
        except KeyboardInterrupt:
            self.say("■ interrupted")
            success = False
        finally:
            dt = time.monotonic() - t_start
            self.say(f"{'✔ done' if success else '✘ failed'} in {dt:.2f}s — log: {self.log.dir}")
            self.log.log({"event": "result", "success": success, "seconds": dt})
            self.log.close()
            self.log = None
            self.safety.stop()
        return success

    def _replay(self, sk: Skill, params: dict, history: list[str], traj: list) -> tuple[bool, int]:
        steps = []
        for ss in sk.steps:
            d = dict(ss.step)
            for k in ("label", "target", "text", "to_label", "to_target", "near"):
                d[k] = fill(d.get(k), params)
            if isinstance(d.get("expect"), dict) and d["expect"].get("value"):
                d["expect"] = {**d["expect"], "value": fill(d["expect"]["value"], params)}
            steps.append((Step.from_dict(d), fill_anchor(ss.anchor, params)))
        for i, (step, anchor) in enumerate(steps):
            has_next_target = i + 1 < len(steps) and steps[i + 1][0].needs_target
            r = self.execute(step, anchor, prefetch_next=has_next_target)
            history.append(f"[L0] {step.describe()} -> {'OK' if r.ok else 'FAILED: ' + r.msg}")
            if not r.ok:
                return False, i
            traj.append((step, anchor, r.hit, r.before))
        return True, len(sk.steps)

    def _run_steps(self, steps: list[Step], history: list[str], traj: list) -> bool:
        for i, st in enumerate(steps):
            has_next_target = i + 1 < len(steps) and steps[i + 1].needs_target
            r = self.execute(st, prefetch_next=has_next_target)
            history.append(f"{st.describe()} -> {'OK' if r.ok else 'FAILED: ' + r.msg}")
            if not r.ok:
                return False
            traj.append((st, None, r.hit, r.before))
        return True

    @staticmethod
    def _ax_diff_text(prev_lines: list[str] | None, cur_lines: list[str]) -> str:
        if prev_lines is None:
            return ""
        ps, cs = set(prev_lines), set(cur_lines)
        added = [ln for ln in cur_lines if ln not in ps]
        removed = [ln for ln in prev_lines if ln not in cs]
        if not added and not removed:
            return "(no AX changes since last turn)"
        parts = [f"+ {ln}" for ln in added[:20]] + [f"- {ln}" for ln in removed[:15]]
        return "\n".join(parts)

    def _plan_loop(self, task: str, history: list[str], traj: list) -> bool:
        from . import ocr
        sig = inspect.signature(self.planner.plan)
        rich_plan = (
            "ocr_summary" in sig.parameters
            or any(param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values())
        )
        supports_text_first = (
            "include_image" in sig.parameters
            or any(param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values())
        )
        use_session = (
            bool(getattr(self.planner, "supports_session", False))
            and getattr(self.planner.plan, "__func__", None) is Planner.plan
        )
        session = self.planner.start_session(task) if use_session else None
        force_vision = False
        want_all_som = False
        want_roi: str | None = None
        prev_ax_lines: list[str] | None = None
        prev_bundle: str = ""
        last_turn_results: list[str] = list(history)
        last_round_sigs: list[tuple] = []
        consecutive_stalls = 0
        self.last_summary = ""

        for rnd in range(self.cfg.max_rounds):
            p = self.observe()
            t0 = time.monotonic()
            nodes = p.ax_nodes() if ax.is_trusted() else []
            sr = p.screen_rect
            summary = ax.summarize(nodes, clip=sr) if nodes else ""
            cur_ax_lines = summary.splitlines() if summary else []
            cur_bundle = p.info.get("bundle", "")
            ax_diff = self._ax_diff_text(prev_ax_lines, cur_ax_lines) if (prev_ax_lines is not None and cur_bundle == prev_bundle) else ""
            prev_ax_lines = cur_ax_lines
            prev_bundle = cur_bundle
            script_hint = ""
            if self.cfg.auto_script:
                cap = scripting.probe_app_scriptability(
                    p.info.get("app", ""), cur_bundle, p.info.get("pid"),
                )
                script_hint = cap.format_for_planner()

            recovery_hint = ""
            if consecutive_stalls >= 1:
                recovery_hint = (
                    "[RECOVERY] Previous actions failed or repeated without progress. "
                    "Do NOT repeat the same action. Switch strategy: use a hotkey, scroll, click a numbered [#N] SoM control, "
                    "or call request_vision(som=true) to inspect the UI closely."
                )

            if use_session and session is not None:
                som_list = p.som_nodes(include_labeled=want_all_som) if nodes else []
                som_txt = ax.format_som(som_list, sr) if som_list else ""
                ocr_txt = ""
                ax_line_cnt = len(cur_ax_lines)
                if ax_line_cnt < 8 or consecutive_stalls >= 1:
                    ocr_txt = ocr.summarize(p.ocr_lines(accurate=True))
                include_img = True
                if (self.cfg.planner_text_first and not force_vision and not want_all_som
                        and want_roi is None and ax_line_cnt >= 10 and not som_list):
                    include_img = False
                frame_in = p.frame if include_img else None
                if frame_in is not None and want_roi:
                    roi_r = parse_roi(want_roi, sr)
                    if roi_r is not None:
                        try:
                            frame_in = frame_in.crop_screen(roi_r)
                        except ValueError:
                            pass
                want_roi = None
                plan = session.step(
                    frame_in, p.info, summary, last_turn_results,
                    ocr_summary=ocr_txt, som_summary=som_txt,
                    som_nodes=som_list if (include_img and frame_in is p.frame) else None,
                    ax_diff=ax_diff, script_hint=script_hint, recovery_hint=recovery_hint, include_image=include_img,
                )
                if plan.status == "need_vision":
                    force_vision = True
                    want_all_som = want_all_som or plan.want_som
                    som_list2 = p.som_nodes(include_labeled=want_all_som) if nodes else []
                    som_txt2 = ax.format_som(som_list2, sr) if som_list2 else ""
                    frame2 = p.frame
                    if plan.want_roi:
                        roi_r = parse_roi(plan.want_roi, sr)
                        if roi_r is not None:
                            try:
                                frame2 = frame2.crop_screen(roi_r)
                            except ValueError:
                                pass
                    plan = session.step(
                        frame2, p.info, summary, [],
                        ocr_summary=ocr_txt or ocr.summarize(p.ocr_lines(accurate=True)),
                        som_summary=som_txt2,
                        som_nodes=som_list2 if frame2 is p.frame else None,
                        ax_diff="", recovery_hint=recovery_hint, include_image=True,
                    )
            elif rich_plan:
                som_list = p.som_nodes() if nodes else []
                som_txt = ax.format_som(som_list, sr) if som_list else ""
                ocr_txt = ""
                ax_line_cnt = len(cur_ax_lines)
                if ax_line_cnt < 8:
                    ocr_txt = ocr.summarize(p.ocr_lines(accurate=True))
                include_img = True
                if (supports_text_first and self.cfg.planner_text_first and not force_vision
                        and ax_line_cnt >= 10 and not som_list):
                    include_img = False
                plan = self.planner.plan(
                    task, p.frame if include_img else None, p.info, summary, history,
                    ocr_summary=ocr_txt, som_summary=som_txt, som_nodes=som_list if include_img else None,
                    include_image=include_img,
                )
                if plan.status == "need_vision" and not include_img:
                    force_vision = True
                    plan = self.planner.plan(
                        task, p.frame, p.info, summary, history,
                        ocr_summary=ocr_txt, som_summary=som_txt, som_nodes=som_list,
                        include_image=True,
                    )
            else:
                plan = self.planner.plan(task, p.frame, p.info, summary, history)

            dt = (time.monotonic() - t0) * 1000
            self.say(f"🧠 L2 round {rnd + 1} ({dt:.0f} ms) [{plan.status}] {plan.thought}")
            if self.log:
                self.log.log({"event": "plan", "round": rnd + 1, "ms": dt, "status": plan.status,
                              "thought": plan.thought, "summary": plan.summary,
                              "steps": [s.to_dict() for s in plan.steps]})
            if plan.status == "fail":
                self.last_summary = plan.summary or plan.thought
                return False
            if not plan.steps:
                if plan.status == "done":
                    self.last_summary = plan.summary or plan.thought
                    if self.last_summary:
                        self.say(f"💬 {self.last_summary}")
                    return True
                msg = "(planner returned no steps)"
                history.append(msg)
                last_turn_results = [msg]
                consecutive_stalls += 1
                force_vision = True
                want_all_som = True
                continue

            cur_sigs = [st.signature() for st in plan.steps]
            repeated_round = bool(last_round_sigs and cur_sigs == last_round_sigs)
            last_round_sigs = cur_sigs
            turn_results: list[str] = []
            all_ok = True
            for i, st in enumerate(plan.steps):
                has_next_target = i + 1 < len(plan.steps) and plan.steps[i + 1].needs_target
                need_next_round = i == len(plan.steps) - 1 and plan.status != "done"
                r = self.execute(st, prefetch_next=(has_next_target or need_next_round))
                line = f"{st.describe()} -> {'OK' if r.ok else 'FAILED: ' + r.msg}"
                if r.ok and st.action in ("shell", "applescript", "cdp") and r.msg and r.msg != "ok":
                    line = f"{st.describe()} -> OK: {r.msg}"
                history.append(line)
                turn_results.append(line)
                if not r.ok:
                    all_ok = False
                    force_vision = True
                    break
                traj.append((st, None, r.hit, r.before))
            last_turn_results = turn_results
            if all_ok:
                if repeated_round:
                    consecutive_stalls += 1
                    force_vision = True
                    want_all_som = True
                else:
                    consecutive_stalls = 0
                    force_vision = False
                    want_all_som = False
                if plan.status == "done":
                    self.last_summary = plan.summary or plan.thought
                    if self.last_summary:
                        self.say(f"💬 {self.last_summary}")
                    return True
            else:
                consecutive_stalls += 1
                want_all_som = consecutive_stalls >= 1
        return False

    def _save_skill(self, key: str, task: str, params: dict, bundle: str, traj: list) -> None:
        sk = Skill(key=key, task=normalize_task(task, params), bundle=bundle)
        for i, (st, anchor, hit, before) in enumerate(traj):
            d = st.to_dict()
            for k in ("label", "target", "text", "to_label", "to_target", "near"):
                d[k] = templatize(d.get(k), params)
            if isinstance(d.get("expect"), dict) and d["expect"].get("value"):
                d["expect"] = {**d["expect"], "value": templatize(d["expect"]["value"], params)}
            if anchor is None and hit is not None and before is not None:
                anchor = self.skills.make_anchor(key, i, hit, before)
            anchor = templatize_anchor(anchor, params)
            sk.steps.append(SkillStep(d, anchor))
        self.skills.save(sk)
        self.say(f"💾 saved L0 skill {key} ({len(sk.steps)} steps) — next run of this task will replay without the LLM")
