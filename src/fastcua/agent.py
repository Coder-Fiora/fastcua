"""Main control loop: L0 skill replay → L1 grounding → L2 planning, with verification at every step."""
from __future__ import annotations

import contextlib
import inspect
import math
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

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

if TYPE_CHECKING:
    from .session import BackgroundSession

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


class _LiveTakeoverGate:
    """Thread-safe pause/takeover/resume gate for RealtimeEngine + PreviewClient."""

    def __init__(self, backend_ctx, capture_fn, safety: Safety, *, backend_name: str = "desktop") -> None:
        self.backend_ctx = backend_ctx
        self.capture_fn = capture_fn
        self.safety = safety
        self.backend_name = backend_name
        self.preview = None
        self.paused = False
        self._resuming = False
        self._resume_gen = 0
        self._resumed_pending = False
        self.rev = 0
        self._closed = False
        self._ev = threading.Event()
        self._ev.set()
        self._lock = threading.RLock()
        self._mirror_thread: threading.Thread | None = None
        self._mirror_gen = 0

    def _mirror_loop(self, gen: int | None = None) -> None:
        missing_checks = 0
        while not self._closed and self.paused and not self.safety._killed.is_set():
            if gen is not None and self._mirror_gen != gen:
                break
            if self.backend_ctx is not None:
                has_win = getattr(self.backend_ctx, "has_live_window", None)
                if callable(has_win):
                    try:
                        if not has_win():
                            missing_checks += 1
                            if missing_checks >= 2:
                                with self._lock:
                                    if not self.paused or self._closed or (gen is not None and gen != self._mirror_gen):
                                        return
                                    self.safety.kill()
                                if self.preview is not None:
                                    try:
                                        self.preview.close()
                                    except Exception:
                                        pass
                                self.close()
                                break
                            time.sleep(0.15)
                            continue
                        missing_checks = 0
                    except Exception:
                        pass
            if self._resuming or getattr(self.preview, "streaming", False):
                time.sleep(0.3)
                continue
            if self.preview is not None and (self.capture_fn is not None or self.backend_ctx is not None):
                try:
                    cap_prev = getattr(self.backend_ctx, "capture_for_preview", None) if self.backend_ctx is not None else None
                    if callable(cap_prev):
                        fr, _ = cap_prev()
                    elif self.capture_fn is not None:
                        fr, _ = self.capture_fn()
                    else:
                        fr = None
                    if fr is not None:
                        h, w = fr.image.shape[:2]
                        if max(h, w) > 480:
                            f = 480.0 / max(h, w)
                            import cv2
                            img = cv2.resize(fr.image, (max(1, int(round(w * f))), max(1, int(round(h * f)))), interpolation=cv2.INTER_LINEAR)
                            fr = Frame(img, fr.origin_x, fr.origin_y, fr.px_per_pt, fr.ts, fr.scale_y)
                        self.preview.update(fr.encode_jpeg(65), status="user takeover", backend=self.backend_name, paused=None)
                except Exception:
                    pass
            for _ in range(2):
                if self._closed or not self.paused or self.safety._killed.is_set() or (gen is not None and self._mirror_gen != gen):
                    break
                time.sleep(0.1)

    def takeover(self) -> bool:
        with self._lock:
            if self._closed or (self.paused and not self._resuming):
                return False
            self._resuming = False
            self._resume_gen += 1
            self.paused = True
            self._resumed_pending = True
            self.rev += 1
            self._ev.clear()
            self._mirror_gen += 1
            gen = self._mirror_gen
            ctx = self.backend_ctx
            prev = self.preview
        if prev is not None:
            try:
                prev.set_paused(True)
            except Exception:
                pass
        reveal = getattr(ctx, "reveal_for_user", None) if ctx is not None else None
        if callable(reveal):
            try:
                reveal()
            except Exception:
                pass
        t = threading.Thread(target=self._mirror_loop, args=(gen,), daemon=True, name="fc-rt-mirror")
        self._mirror_thread = t
        t.start()
        return True

    def resume(self) -> bool:
        with self._lock:
            if self._closed or not self.paused or self._resuming:
                return False
            self._resuming = True
            self._resume_gen += 1
            my_gen = self._resume_gen
            my_rev = self.rev
            ctx = self.backend_ctx
            prev = self.preview
        try:
            hide_fn = getattr(ctx, "hide_for_background", None) if ctx is not None else None
            if callable(hide_fn):
                hide_fn()
            fr = None
            if self.capture_fn is not None:
                fr, _ = self.capture_fn()
            with self._lock:
                if self._closed or self._resume_gen != my_gen or self.rev != my_rev or not self._resuming:
                    return False
                self._mirror_gen += 1
                self.paused = False
                self._resuming = False
                self._ev.set()
            if fr is not None and prev is not None and not getattr(prev, "streaming", False):
                try:
                    h, w = fr.image.shape[:2]
                    if max(h, w) > 480:
                        f = 480.0 / max(h, w)
                        import cv2
                        img = cv2.resize(fr.image, (max(1, int(round(w * f))), max(1, int(round(h * f)))), interpolation=cv2.INTER_LINEAR)
                        fr = Frame(img, fr.origin_x, fr.origin_y, fr.px_per_pt, fr.ts, fr.scale_y)
                    prev.update(fr.encode_jpeg(65), status="resumed", backend=self.backend_name, paused=None)
                except Exception:
                    pass
            if prev is not None:
                try:
                    prev.set_paused(False)
                except Exception:
                    pass
            return True
        except Exception:
            with self._lock:
                if self._resume_gen == my_gen:
                    self._resuming = False
                    self.paused = True
                    self._ev.clear()
            raise

    def wait_until_resumed(self) -> None:
        while not self._closed and self.paused:
            self.safety.check()
            self._ev.wait(timeout=0.2)
        self.safety.check()

    def consume_resumed(self) -> bool:
        with self._lock:
            val = self._resumed_pending
            self._resumed_pending = False
            return val

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self.paused = False
            self._ev.set()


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
        self.bg_session: BackgroundSession | None = None
        self.target_lost = False
        self._exec_lock: threading.Lock | None = None
        self._hud_stop_handler = None
        self._session_stop_lock = threading.Lock()
        self._session_stop_pending = threading.Event()
        if warmup:
            self._warmup()

    @property
    def in_background(self) -> bool:
        return bool(self.bg_session is not None and self.bg_session.is_alive())

    def session_status(self) -> dict:
        if self.session_stop_pending:
            return {"alive": False, "backend": "desktop", "state": "stopping"}
        sess = self.bg_session
        if sess is not None and sess.is_alive():
            return sess.info_dict()
        if self.target_lost or sess is not None:
            return {"alive": False, "state": "disconnected", "backend": getattr(sess, "backend", None)}
        return {"alive": False, "backend": "desktop"}

    def _require_live_bg_session(self) -> BackgroundSession | None:
        self.safety.check_cancelled()
        sess = self.bg_session
        if sess is None:
            if self.target_lost:
                raise RuntimeError("background target unavailable; start a session or run 'fastcua session stop' to clear the failed target")
            return None
        if not sess.is_alive():
            self.perc = None
            raise RuntimeError(
                f"Background session ({sess.backend}) is disconnected; refusing to fall back to local desktop"
            )
        return sess

    def _assert_pinned_bg_session(
        self,
        sess: BackgroundSession,
        start_rev: int | None = None,
        *,
        check_paused: bool = True,
    ) -> None:
        from .session import TakeoverResumed
        if self.safety._killed.is_set() or sess.stopped_by_user:
            raise Aborted("stopped from preview HUD")
        if self.bg_session is not sess or not sess.is_alive():
            self.perc = None
            raise RuntimeError(
                f"Background session ({sess.backend}) was closed, replaced, or disconnected; refusing to fall back to local desktop"
            )
        if check_paused and (sess.paused or sess.user_intervened):
            self.perc = None
            raise TakeoverResumed("user took over during step execution; aborting remaining input")
        if start_rev is not None and sess.takeover_rev != start_rev:
            self.perc = None
            raise TakeoverResumed("user takeover occurred during step execution; aborting stale step")

    @property
    def active_input(self):
        sess = self._require_live_bg_session()
        if sess is not None:
            return sess.input
        return self.input

    def _wait_if_paused(self, sess: BackgroundSession, *, raise_if_intervened: bool = True) -> None:
        from .session import TakeoverResumed
        if sess.paused:
            resumed = sess.wait_until_resumed()
            if sess.stopped_by_user:
                self.close_session()
                raise Aborted("stopped from preview HUD")
            if not resumed:
                self.perc = None
                raise Aborted("background session disconnected during takeover")
        if raise_if_intervened and sess.consume_user_intervened():
            self.perc = None
            raise TakeoverResumed("user took over and handed control back; re-observe and plan next step")

    def _on_bg_user_stop(self) -> None:
        if self._hud_stop_handler is not None:
            self._hud_stop_handler()
            return
        self.safety.kill()
        lock = self._exec_lock
        if lock is None or lock.acquire(blocking=False):
            try:
                self.close_session(reset_safety=False)
            finally:
                if lock is not None:
                    lock.release()
        else:
            sess = self.bg_session
            if sess is not None and sess.preview is not None:
                try:
                    sess.preview.close()
                except Exception:
                    pass

    def _session_matches(
        self,
        sess: BackgroundSession,
        *,
        task: str = "",
        backend: str | None = None,
        url: str | None = None,
        app: str | None = None,
        headless: bool | None = None,
        cdp_port: int | None = None,
        virtual_display: bool = False,
        window_id: int | None = None,
        vm_url: str | None = None,
        vm_name: str | None = None,
        vm_token: str | None = None,
        vm_allow_insecure_http: bool | None = None,
    ) -> tuple[bool, object | None]:
        from .realtime import auto_select_backend

        req_be = (backend or "").strip().lower() or None
        if req_be == "desktop" and window_id is None:
            return False, None
        choice = auto_select_backend(
            task,
            backend=backend,
            default_backend=self.cfg.realtime_backend,
            url=url,
            app=app,
            cdp_port=cdp_port,
            headless=bool(headless is True),
            vm_url=vm_url,
            vm_name=vm_name,
            vm_token=vm_token,
            vm_allow_insecure_http=vm_allow_insecure_http,
            virtual_display=virtual_display,
            window_id=window_id,
            default_vm_url=self.cfg.vm_url,
            default_vm_name=self.cfg.vm_name,
            default_cdp_url=self.cfg.cdp_default_url,
        )
        if req_be is not None and req_be != "auto" and req_be != sess.backend:
            return False, choice
        if choice.backend != "desktop" and choice.backend != sess.backend:
            return False, choice
        eff_app = (app or "").strip() or (choice.app or "").strip()
        if eff_app and (sess.app or "").lower() != eff_app.lower():
            matches_app = getattr(getattr(sess, "backend_obj", None), "matches_app", None)
            if sess.backend != "pid" or not callable(matches_app) or not matches_app(eff_app):
                return False, choice
        if headless is not None and sess.backend == "cdp" and sess.headless != bool(headless):
            return False, choice
        if cdp_port is not None and sess.cdp_port != cdp_port:
            return False, choice
        if window_id is not None and getattr(sess.backend_obj, "requested_window_id", None) != window_id:
            return False, choice
        if virtual_display and not sess.virtual_display:
            return False, choice
        eff_vm_url = (vm_url or "").strip() or (choice.vm_url or "").strip()
        if eff_vm_url and sess.vm_url != eff_vm_url:
            return False, choice
        eff_vm_name = (vm_name or "").strip() or (choice.vm_name or "").strip()
        if eff_vm_name and sess.vm_name != eff_vm_name:
            return False, choice
        if sess.backend == "vm":
            if vm_token is not None or self.cfg.vm_token:
                eff_vm_token = vm_token if vm_token is not None else self.cfg.vm_token
                if (getattr(sess, "_vm_token", None) or None) != (eff_vm_token or None):
                    return False, choice
            if vm_allow_insecure_http is not None or self.cfg.vm_allow_insecure_http:
                eff_allow_http = (
                    self.cfg.vm_allow_insecure_http
                    if vm_allow_insecure_http is None
                    else bool(vm_allow_insecure_http)
                )
                if bool(getattr(sess, "vm_allow_insecure_http", False)) != eff_allow_http:
                    return False, choice
        return True, choice

    def start_session(
        self,
        *,
        task: str = "",
        backend: str | None = None,
        url: str | None = None,
        app: str | None = None,
        headless: bool | None = None,
        cdp_port: int | None = None,
        virtual_display: bool = False,
        window_id: int | None = None,
        vm_url: str | None = None,
        vm_name: str | None = None,
        vm_token: str | None = None,
        vm_allow_insecure_http: bool | None = None,
        preview: bool | None = None,
        reset: bool = False,
        default_to_cdp: bool = False,
    ) -> BackgroundSession | None:
        from .session import BackgroundSession

        self.safety.check_cancelled()
        if self.bg_session is not None and self.bg_session.is_alive():
            matches, choice = self._session_matches(
                self.bg_session,
                task=task,
                backend=backend,
                url=url,
                app=app,
                headless=headless,
                cdp_port=cdp_port,
                virtual_display=virtual_display,
                window_id=window_id,
                vm_url=vm_url,
                vm_name=vm_name,
                vm_token=vm_token,
                vm_allow_insecure_http=vm_allow_insecure_http,
            )
            if matches and (not reset or self.bg_session.backend == "cdp"):
                if reset:
                    reset_rev = self.bg_session.takeover_rev
                    if self.bg_session.paused and not self.bg_session.resume():
                        raise Aborted("reset cancelled during takeover")
                    self._assert_pinned_bg_session(self.bg_session, reset_rev, check_paused=False)
                    if self.bg_session.paused:
                        raise Aborted("reset cancelled during takeover")
                    self.bg_session.step_count = 0
                    self.bg_session.user_intervened = False
                if preview is not None or (default_to_cdp and getattr(self.bg_session, "preview_requested", False)):
                    self.bg_session.ensure_preview(preview is not False, owner_pid=self.cfg.preview_owner_pid)
                explicit_url = (url or "").strip()
                task_url = "" if getattr(choice, "url_from_default", False) else (getattr(choice, "url", None) or "").strip()
                eff_url = explicit_url or task_url
                if self.bg_session.backend == "cdp":
                    from .cdp_live import normalize_page_url
                    obj = self.bg_session.backend_obj
                    sync_fn = getattr(obj, "sync_active_target", None)
                    if callable(sync_fn):
                        try:
                            sync_fn(min_interval_s=0.0, allow_tab_switch=False)
                        except Exception:
                            pass
                    cur_url = getattr(obj, "url", None) or self.bg_session.url or ""
                    if reset:
                        reload_url = eff_url or cur_url
                        if reload_url and reload_url != "about:blank":
                            self._assert_pinned_bg_session(self.bg_session, reset_rev)
                            self.bg_session.navigate(reload_url, force_reload=True)
                    elif default_to_cdp and explicit_url and explicit_url != "about:blank":
                        self.bg_session.navigate(explicit_url, force_reload=True)
                    elif eff_url and normalize_page_url(eff_url) != normalize_page_url(cur_url):
                        self.bg_session.navigate(eff_url)
                self.safety.reset()
                self.perc = None
                self._last_obs_lines = None
                try:
                    if self.bg_session.backend == "pid":
                        fr = self.bg_session.initial_frame()
                    else:
                        fr, _ = self.bg_session.capture()
                except Exception as e:
                    self.close_session(reset_safety=False)
                    self.target_lost = True
                    raise RuntimeError(
                        f"Reused background session failed capture ({e}); refusing to continue with unhealthy session"
                    ) from e
                try:
                    if (fr is not None and self.bg_session.backend == "pid"
                            and self.bg_session.preview_requested and self.bg_session.preview is None):
                        self.bg_session.ensure_preview(True, owner_pid=self.cfg.preview_owner_pid)
                    self.bg_session.push_preview(fr, status="reused")
                except Exception:
                    pass
                return self.bg_session
            req_be_norm = (backend or "").strip().lower() or None
            if (
                not matches
                and req_be_norm != "desktop"
                and choice is not None
                and getattr(choice, "backend", None) == "desktop"
                and not default_to_cdp
            ):
                raise RuntimeError(
                    f"Options did not match active {self.bg_session.backend!r} session and resolved to desktop; "
                    "refusing to close background session and fall back to desktop"
                )
            self.close_session()
        elif self.bg_session is not None:
            if reset or not default_to_cdp:
                raise Aborted("background target stopped or disconnected; start a new session explicitly")
            self.close_session()

        self.safety.check_cancelled()
        was_lost = self.target_lost
        self.target_lost = True
        sess = BackgroundSession.start_from_options(
            self.cfg,
            task=task,
            backend=backend,
            url=url,
            app=app,
            headless=headless,
            cdp_port=cdp_port,
            virtual_display=virtual_display,
            window_id=window_id,
            vm_url=vm_url,
            vm_name=vm_name,
            vm_token=vm_token,
            vm_allow_insecure_http=vm_allow_insecure_http,
            preview=preview,
            on_user_stop=self._on_bg_user_stop,
            default_to_cdp=default_to_cdp,
            force_reload=bool(reset or (default_to_cdp and bool((url or "").strip()))),
        )
        try:
            if getattr(sess, "stopped_by_user", False):
                raise Aborted("session stopped during startup")
            if sess is None and was_lost and backend != "desktop":
                raise Aborted("background target lost; specify an explicit target")
            self.safety.reset()
        except Aborted:
            self.target_lost = True
            if sess is not None:
                sess.close()
            raise
        self.bg_session = sess
        self.target_lost = False
        self.perc = None
        self._last_obs_lines = None
        return sess

    @property
    def session_stop_pending(self) -> bool:
        return self._session_stop_pending.is_set()

    def request_session_stop(self) -> bool:
        """Cancel in-flight work now; clear its target state under the execution lock."""
        with self._session_stop_lock:
            self.safety.kill()
            self._session_stop_pending.set()
            sess = self.bg_session
            if sess is not None:
                # Wake paused jobs without a second kill from the HUD callback.
                sess._handle_stop(notify=False)
            return sess is not None or self.target_lost

    def finish_session_stop(self) -> bool:
        """Called under the execution lock, outside the cancelled request's epoch."""
        with self._session_stop_lock:
            if not self.session_stop_pending:
                return False
            self._session_stop_pending.clear()
        self.close_session()
        return True

    def close_session(self, *, reset_safety: bool = True, terminate_browser: bool | None = None) -> bool:
        sess = self.bg_session
        self.target_lost = False
        self.bg_session = None
        self.perc = None
        self._last_obs_lines = None
        if sess is not None:
            sess.close(terminate_browser=terminate_browser)
        if reset_safety:
            self.safety.reset()
        return sess is not None

    @contextlib.contextmanager
    def _bg_safety_guard(self):
        orig_pause = self.safety.pause_on_user_input
        orig_failsafe = self.safety.failsafe_corner
        if self.in_background:
            self.safety.pause_on_user_input = False
            self.safety.failsafe_corner = False
        try:
            yield
        finally:
            self.safety.pause_on_user_input = orig_pause
            self.safety.failsafe_corner = orig_failsafe

    @contextlib.contextmanager
    def desktop_override(self):
        saved = self.bg_session
        saved_lost, self.target_lost = self.target_lost, False
        saved_perc = self.perc
        saved_obs = self._last_obs_lines
        self.bg_session = None
        self.perc = None
        self._last_obs_lines = None
        try:
            yield
        finally:
            self.bg_session = saved
            self.target_lost = saved_lost
            self.perc = saved_perc
            self._last_obs_lines = saved_obs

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
        """Reuse cached Perception across daemon/MCP calls if still fresh and same window/backend."""
        p = self.perc
        if p is None:
            return False
        ttl = self.cfg.daemon_perc_ttl_s if max_age_s is None else max_age_s
        if (time.monotonic() - p.created_at) > ttl:
            self.perc = None
            return False
        if self.bg_session is not None:
            if (not self.bg_session.is_alive()) or self.bg_session.paused or self.bg_session.user_intervened:
                self.perc = None
                return False
            if p.info.get("backend") != self.bg_session.backend:
                self.perc = None
                return False
            return True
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
                ocr_accurate: bool | None = None, *, capture_frame: bool = True,
                consume_intervened: bool = True) -> Perception:
        sess = self._require_live_bg_session()
        if sess is not None:
            self._wait_if_paused(sess, raise_if_intervened=False)
            was_intervened = sess.consume_user_intervened() if consume_intervened else bool(sess.user_intervened)
            if fresh or was_intervened or self.perc is None:
                self.perc = Perception(
                    self.cfg,
                    capture_fn=sess.capture,
                    ax_fn=sess.ax_nodes,
                    text_fn=sess.page_text,
                    capture_frame=True,
                ).prefetch(ax_on=ax_on, ocr_on=False)
                if ocr_on:
                    self.perc.ocr_future(accurate=ocr_accurate)
                if self.perc.has_frame:
                    sess.push_preview(
                        self.perc.frame,
                        status=self.perc.info.get("window_title") or "observe",
                    )
            else:
                if ax_on:
                    self.perc.ax_future()
                if ocr_on:
                    self.perc.ocr_future(accurate=ocr_accurate)
            return self.perc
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
        sess = self._require_live_bg_session()
        if sess is not None:
            if wr_frame is not None:
                info: dict = {"backend": sess.backend, "window_rect": wr_frame.screen_rect}
                if sess.backend == "cdp":
                    pinfo = sess.backend_obj.page_info() if hasattr(sess.backend_obj, "page_info") else {"title": "", "url": sess.url or ""}
                    info.update({
                        "app": "Chrome (CDP)",
                        "bundle": "fastcua.cdp",
                        "window_title": pinfo.get("title", ""),
                        "url": pinfo.get("url", sess.url or ""),
                    })
                    if info.get("url"):
                        sess.url = str(info["url"])
                elif sess.backend == "pid":
                    info.update({
                        "app": sess.app or "",
                        "bundle": "",
                        "pid": getattr(sess.backend_obj, "pid", None),
                    })
                elif sess.backend == "vm":
                    info.update({
                        "app": "VM",
                        "bundle": "fastcua.vm",
                        "window_title": sess.vm_name or sess.vm_url or "VM",
                    })
                p = Perception(
                    self.cfg,
                    frame=wr_frame,
                    info=info,
                    capture_fn=sess.capture,
                    ax_fn=sess.ax_nodes,
                    text_fn=sess.page_text,
                ).prefetch(ax_on=ax_on, ocr_on=False)
                if ocr_on:
                    p.ocr_future(accurate=ocr_accurate)
                self.perc = p
                return p
            return self.observe(fresh=True, ax_on=ax_on, ocr_on=ocr_on, ocr_accurate=ocr_accurate, consume_intervened=False)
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
        explicit_timeout: bool = False,
    ) -> tuple[bool, Perception]:
        from . import ocr
        t0 = time.monotonic()
        deadline = t0 + max(0.05, min(timeout_s, 30.0))
        prev_ocr_t = thumb(initial.frame) if (skip_initial and initial is not None and initial.has_frame) else None
        last_ocr_found = False
        checked_ocr = False
        static_since: float | None = None
        cur = None if skip_initial else initial
        if skip_initial:
            time.sleep(0.02 if ax_fast_first else 0.06)
        bg = self._require_live_bg_session()
        ax_trusted = (bg is not None and bg.backend in ("cdp", "pid")) or ax.is_trusted()
        while True:
            if bg is not None:
                self._require_live_bg_session()
            if bg is not None and (bg.paused or bg.user_intervened):
                self._wait_if_paused(bg, raise_if_intervened=True)
            ax_only_turn = (
                bg is None
                and ax_fast_first
                and ax_trusted
                and (time.monotonic() - t0) < min(0.12, timeout_s * 0.6)
            )
            if cur is None:
                if bg is not None:
                    cur = Perception(
                        self.cfg,
                        capture_fn=bg.capture,
                        ax_fn=bg.ax_nodes,
                        text_fn=bg.page_text,
                        capture_frame=True,
                    ).prefetch(ax_on=ax_on, ocr_on=False)
                else:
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
                    if bg is not None:
                        bg.push_preview(cur.frame, status=f"wait {val[:20]}")
                    need_acc = self.cfg.ocr_accurate or not val.isascii()
                    last_ocr_found = ocr.contains_text(cur.ocr_lines(accurate=need_acc), val)
                    prev_ocr_t = cur_t
                    checked_ocr = True
                    static_since = time.monotonic()
                elif static_since is None:
                    static_since = time.monotonic()
                found = last_ocr_found
            if (found if appear else not found):
                if bg is not None and cur.has_frame:
                    bg.push_preview(cur.frame, status=f"ready ({val[:20]})")
                return True, cur
            now = time.monotonic()
            if (
                not explicit_timeout
                and appear
                and checked_ocr
                and not last_ocr_found
                and static_since is not None
                and (now - static_since) >= 0.4
                and (now - t0) >= 0.35
            ):
                if bg is not None and cur.has_frame:
                    bg.push_preview(cur.frame, status=f"mismatch ({val[:20]})")
                return False, cur
            if now >= deadline:
                if bg is not None and cur.has_frame:
                    bg.push_preview(cur.frame, status=f"timeout ({val[:20]})")
                return False, cur
            time.sleep(0.025 if ax_fast_first else 0.06)
            cur = None

    # ------------------------------------------------------------------ step execution
    def execute(self, step: Step, anchor: Anchor | None = None, *,
                prefetch_next: bool = True, prefetch_ocr: bool = False,
                ocr_accurate: bool | None = None) -> StepResult:
        self.safety.check_cancelled()
        if self.bg_session is not None and self.bg_session.stopped_by_user:
            self.close_session(reset_safety=False)
            raise Aborted("stopped from preview HUD")
        if self.safety._killed.is_set():
            raise Aborted("stopped from preview HUD")
        with self._bg_safety_guard():
            return self._execute_impl(
                step,
                anchor,
                prefetch_next=prefetch_next,
                prefetch_ocr=prefetch_ocr,
                ocr_accurate=ocr_accurate,
            )

    def _execute_impl(self, step: Step, anchor: Anchor | None = None, *,
                      prefetch_next: bool = True, prefetch_ocr: bool = False,
                      ocr_accurate: bool | None = None) -> StepResult:
        t_all = time.monotonic()
        tm: dict[str, float] = {}
        sess = self._require_live_bg_session()
        in_bg = sess is not None
        start_rev: int | None = None
        if in_bg and sess is not None:
            self._wait_if_paused(sess, raise_if_intervened=True)
            start_rev = sess.takeover_rev
            if sess.backend == "pid" and getattr(sess.backend_obj, "image_unavailable", False):
                res = StepResult(False, step, "PID window is read-only; restore it and observe again before input")
                self._report(res)
                return res
            if step.action in ("shell", "applescript"):
                res = StepResult(
                    False,
                    step,
                    f"{step.action} is not supported on isolated {sess.backend!r} session; refusing host execution",
                )
                self._report(res)
                return res
        need_window = (not in_bg) and not (step.action in ("shell", "applescript", "cdp", "goto") and not step.app)
        pre_rect, pre_info = frontmost_window() if need_window else (None, {})
        pre_app, pre_bundle = pre_info.get("app", ""), pre_info.get("bundle", "")
        paused = self.safety.check()
        if not in_bg and paused and step.action != "open_app":
            cur_app, cur_bundle = _frontmost()
            if pre_bundle and cur_bundle and cur_bundle != pre_bundle:
                res = StepResult(False, step, f"focus changed ({pre_app} -> {cur_app}) during user pause")
                self._report(res)
                return res
        else:
            cur_app, cur_bundle = pre_app, pre_bundle
        if not in_bg and step.app and step.action != "open_app":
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

        if step.action == "goto":
            target_url = (step.url or step.text or "").strip()
            sp = urlsplit(target_url)
            if sp.scheme.lower() not in ("http", "https") or not sp.netloc:
                res = StepResult(False, step, f"invalid goto URL: {target_url!r}")
                self._report(res)
                return res
            if not in_bg or sess is None or sess.backend != "cdp":
                res = StepResult(False, step, "goto requires an active CDP background session")
                self._report(res)
                return res
            if not self.safety.approve(step.describe(), step.dangerous or cdp.looks_dangerous_cdp("navigate", target_url)):
                res = StepResult(False, step, "rejected by user (pass --yes-dangerous if non-interactive)")
                self._report(res)
                return res
            self._assert_pinned_bg_session(sess, start_rev)
            t0 = time.monotonic()
            try:
                sess.navigate(target_url)
            except Exception as e:
                tm["act_ms"] = (time.monotonic() - t0) * 1000
                tm["total_ms"] = (time.monotonic() - t_all) * 1000
                res = StepResult(False, step, f"goto error: {e}", None, "cdp-goto", tm, None)
                self._report(res)
                return res
            tm["act_ms"] = (time.monotonic() - t0) * 1000
            self.perc = None
            if in_bg and sess is not None and (sess.paused or sess.user_intervened or sess.takeover_rev != start_rev):
                self._wait_if_paused(sess, raise_if_intervened=True)
                self._assert_pinned_bg_session(sess, start_rev)
            exp = step.expect if isinstance(step.expect, dict) else {}
            exp_type = exp.get("type", "changes")
            val = str(exp.get("value") or "")
            ok_goto = True
            why_goto = f"navigated to {target_url}"
            if exp_type in ("text_appears", "text_disappears") and val:
                appear = exp_type == "text_appears"
                default_to = max(self.cfg.max_settle_s, 1.2)
                timeout_s = _safe_float(exp.get("timeout_s"), default_to, 0.05, 30.0)
                ok_goto, after = self._poll_for_text(
                    val, appear, timeout_s, ax_on=(prefetch_next or True), ax_fast_first=True,
                    explicit_timeout=(exp.get("timeout_s") is not None),
                )
                if ok_goto and prefetch_ocr:
                    after.ocr_future(accurate=ocr_accurate)
                self.perc = after
                sess.push_preview(
                    after.frame if after.has_frame else None,
                    status=f"goto {target_url[:40]}",
                    latency_ms=tm["act_ms"],
                    bump_step=True,
                )
                why_goto = "verified" if ok_goto else (f"expected text {val!r} not found" if appear else f"text {val!r} still present")
            elif prefetch_next or prefetch_ocr:
                after = self.observe(fresh=True, ax_on=prefetch_next, ocr_on=prefetch_ocr, ocr_accurate=ocr_accurate, consume_intervened=False)
                sess.push_preview(
                    after.frame if after.has_frame else None,
                    status=f"goto {target_url[:40]}",
                    latency_ms=tm["act_ms"],
                    bump_step=True,
                )
            else:
                try:
                    fr, _ = sess.capture()
                    sess.push_preview(fr, status=f"goto {target_url[:40]}", latency_ms=tm["act_ms"], bump_step=True)
                except Exception:
                    sess.push_preview(None, status=f"goto {target_url[:40]}", latency_ms=tm["act_ms"], bump_step=True)
            tm["total_ms"] = (time.monotonic() - t_all) * 1000
            if in_bg and sess is not None and (sess.paused or sess.user_intervened or sess.takeover_rev != start_rev):
                self._wait_if_paused(sess, raise_if_intervened=True)
                self._assert_pinned_bg_session(sess, start_rev)
            res = StepResult(ok_goto, step, why_goto, None, "cdp-goto", tm, None)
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
            if in_bg and sess is not None:
                self._assert_pinned_bg_session(sess, start_rev)
                if sess.backend != "cdp" or not hasattr(sess.backend_obj, "run_cdp_op"):
                    res = StepResult(
                        False,
                        step,
                        f"cdp is not supported on isolated {sess.backend!r} session; refusing host execution",
                    )
                    self._report(res)
                    return res
                ok_cdp, msg = sess.backend_obj.run_cdp_op(
                    op,
                    selector=str(spec.get("selector") or ""),
                    text=str(spec.get("text") or step.label or ""),
                    value=str(spec.get("value") or ""),
                    url=str(spec.get("url") or step.url or ""),
                    expression=str(spec.get("expression") or ""),
                )
                method_cdp = "cdp-session"
                try:
                    fr, _ = sess.capture()
                    sess.push_preview(fr, status=f"cdp {op}", latency_ms=(time.monotonic() - t0) * 1000, bump_step=True)
                except Exception:
                    sess.push_preview(None, status=f"cdp {op}", latency_ms=(time.monotonic() - t0) * 1000, bump_step=True)
            else:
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
                method_cdp = "cdp"
            tm["act_ms"] = (time.monotonic() - t0) * 1000
            tm["total_ms"] = (time.monotonic() - t_all) * 1000
            self.perc = None
            if in_bg and sess is not None and (sess.paused or sess.user_intervened or sess.takeover_rev != start_rev):
                self._wait_if_paused(sess, raise_if_intervened=True)
                self._assert_pinned_bg_session(sess, start_rev)
            res = StepResult(ok_cdp, step, msg, None, method_cdp, tm, None)
            self._report(res)
            return res

        exp = step.expect if isinstance(step.expect, dict) else {}
        exp_type = exp.get("type", "changes")
        # Already frontmost with a visible window and no URL to open -> fast no-op
        if (not in_bg and step.action == "open_app" and not step.url and not paused and pre_rect is not None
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
                region = p.screen_rect if (in_bg and p is not None) else (None if in_bg else virtual_screen())
            elif not need_before:
                p = self.perc
                baseline = None
                region = None
            else:
                # Skip eager screen capture when we don't need a frame-diff baseline and AX/direct coords can resolve it
                ax_only_before = (
                    not in_bg
                    and not need_baseline
                    and (
                        (step.xy is not None)
                        or (step.rel is not None)
                        or (step.action == "scroll" and not step.needs_target)
                        or (ax.is_trusted() and bool(step.label or step.som is not None or (anchor and anchor.ax_sig)))
                    )
                )
                p = self.observe(fresh=attempt > 0, ax_on=step.needs_target, capture_frame=(not ax_only_before), consume_intervened=False)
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
                    p = self.observe(fresh=True, ax_on=True, capture_frame=True, consume_intervened=False)  # screen may have been stale
                    hit = self.grounder.locate(step, p)
                    region = p.screen_rect
                    baseline = thumb(p.frame) if need_baseline else None
                tm["locate_ms"] = (time.monotonic() - t0) * 1000
                if hit is None:
                    tm["total_ms"] = (time.monotonic() - t_all) * 1000
                    last = StepResult(False, step, "target not found", timings=tm, before=p)
                    continue
                target_bounds = p.screen_rect if (in_bg and p is not None) else virtual_screen()
                if not target_bounds.contains(hit.x, hit.y):
                    tm["total_ms"] = (time.monotonic() - t_all) * 1000
                    last = StepResult(False, step, f"target off-screen ({hit.x:.0f},{hit.y:.0f})", timings=tm, before=p)
                    continue

            if in_bg and sess is not None:
                if sess.paused or sess.user_intervened:
                    self._wait_if_paused(sess, raise_if_intervened=True)
                self._assert_pinned_bg_session(sess, start_rev)

            t0 = time.monotonic()
            open_pid: int | None = None
            try:
                method, open_pid = self._act(step, hit, p, pinned_sess=sess, start_rev=start_rev)
            except (Aborted, ScreenLockedError, RuntimeError):
                raise
            except Exception as e:
                tm["act_ms"] = (time.monotonic() - t0) * 1000
                tm["total_ms"] = (time.monotonic() - t_all) * 1000
                last = StepResult(False, step, f"action error: {e}", hit=hit, timings=tm, before=p)
                break  # the write may have been delivered
            tm["act_ms"] = (time.monotonic() - t0) * 1000
            if in_bg and sess is not None and step.action != "wait_for":
                is_click = step.action in ("click", "double_click", "triple_click", "right_click", "drag") or (
                    step.action == "type" and hit is not None
                )
                cursor_xy = (hit.x, hit.y) if hit is not None else None
                sess.push_preview(
                    p.frame if (p is not None and p.has_frame) else None,
                    cursor_xy=cursor_xy,
                    click=is_click,
                    status=step.describe(),
                    latency_ms=tm["act_ms"],
                    bump_step=True,
                )

            t_wait = time.monotonic()
            # ---- conditional wait ----
            if step.action == "wait_for":
                val = str(exp.get("value") or step.label or "")
                appear = exp_type != "text_disappears"
                timeout_s = _safe_float(exp.get("timeout_s") or step.text, 5.0, 0.05, 30.0)
                if val:
                    ok, after = self._poll_for_text(val, appear, timeout_s, ax_on=(prefetch_next or True), ax_fast_first=True, explicit_timeout=True)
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
                if in_bg and sess is not None:
                    win_rect = p.screen_rect if p is not None else sess.capture()[0].screen_rect
                else:
                    win_rect = self._wait_app(step.text or "", target_pid=open_pid)
                if exp_type == "none":
                    time.sleep(0.03)
                    if in_bg and sess is not None and (sess.paused or sess.user_intervened or sess.takeover_rev != start_rev):
                        self._wait_if_paused(sess, raise_if_intervened=True)
                        self._assert_pinned_bg_session(sess, start_rev)
                    if prefetch_next or prefetch_ocr:
                        self.observe(
                            fresh=True, ax_on=prefetch_next, ocr_on=prefetch_ocr, ocr_accurate=ocr_accurate,
                            capture_frame=(in_bg or prefetch_ocr or not ax.is_trusted()),
                            consume_intervened=False,
                        )
                    else:
                        self.perc = None
                        if in_bg and sess is not None:
                            try:
                                fr, _ = sess.capture()
                                sess.push_preview(fr, status=step.describe(), latency_ms=tm["act_ms"])
                            except Exception:
                                pass
                    tm["settle_ms"] = (time.monotonic() - t_wait) * 1000
                    tm["verify_ms"] = 0.0
                    tm["total_ms"] = (time.monotonic() - t_all) * 1000
                    if in_bg and sess is not None and (sess.paused or sess.user_intervened or sess.takeover_rev != start_rev):
                        self._wait_if_paused(sess, raise_if_intervened=True)
                        self._assert_pinned_bg_session(sess, start_rev)
                    last = StepResult(True, step, "ok", hit, method, tm, p)
                    break
                region = win_rect if in_bg else (win_rect.intersect(virtual_screen()) or win_rect)
            elif exp_type == "none":
                if step.action != "wait":
                    time.sleep(0.015 if (prefetch_next or prefetch_ocr) else 0.01)
                if in_bg and sess is not None and (sess.paused or sess.user_intervened or sess.takeover_rev != start_rev):
                    self._wait_if_paused(sess, raise_if_intervened=True)
                    self._assert_pinned_bg_session(sess, start_rev)
                if prefetch_next or prefetch_ocr:
                    self.observe(
                        fresh=True, ax_on=prefetch_next, ocr_on=prefetch_ocr, ocr_accurate=ocr_accurate,
                        capture_frame=(in_bg or prefetch_ocr or not ax.is_trusted()),
                        consume_intervened=False,
                    )
                else:
                    self.perc = None
                    if in_bg and sess is not None:
                        try:
                            fr, _ = sess.capture()
                            sess.push_preview(fr, status=step.describe(), latency_ms=tm["act_ms"])
                        except Exception:
                            pass
                tm["settle_ms"] = (time.monotonic() - t_wait) * 1000
                tm["verify_ms"] = 0.0
                tm["total_ms"] = (time.monotonic() - t_all) * 1000
                if in_bg and sess is not None and (sess.paused or sess.user_intervened or sess.takeover_rev != start_rev):
                    self._wait_if_paused(sess, raise_if_intervened=True)
                    self._assert_pinned_bg_session(sess, start_rev)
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
                    explicit_timeout=(exp.get("timeout_s") is not None),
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
                break

            # ---- wait: frame diff instead of sleep (with caret mask + zero-copy fast_thumb) ----
            masks: list[Rect] | None = None
            if not in_bg and step.action not in ("type", "open_app") and ax.is_trusted():
                f_rect, f_role = ax.focused_rect()
                if f_rect is not None and f_role in ax.TEXT_ROLES:
                    if hit is None or not f_rect.contains(hit.x, hit.y):
                        masks = [f_rect]
            use_fast_thumb = (not in_bg) and (capture is _ORIG_CAPTURE and region is not None)
            cap_fn = (lambda: sess.capture()[0]) if (in_bg and sess is not None) else (lambda: capture(region))
            wr = wait_change_and_settle(
                cap_fn, baseline,
                change_timeout_s=self.cfg.change_timeout_s,
                settle_ms=self.cfg.settle_ms, poll_ms=self.cfg.poll_ms, threshold=self.cfg.diff_threshold,
                max_total_s=self.cfg.open_app_max_settle_s if step.action == "open_app" else self.cfg.max_settle_s,
                masks=masks,
                fast_thumb=(lambda reg=region, ms=masks: capture_fast_thumb(reg, masks=ms)) if use_fast_thumb else None,
            )
            tm["settle_ms"] = (time.monotonic() - t_wait) * 1000
            if in_bg and sess is not None and (sess.paused or sess.user_intervened):
                self._wait_if_paused(sess, raise_if_intervened=True)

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
            if in_bg and sess is not None and after.has_frame:
                sess.push_preview(
                    after.frame,
                    status=after.info.get("window_title") or step.describe(),
                    latency_ms=tm["total_ms"],
                )
            last = StepResult(ok, step, why, hit, method, tm, p)
            if ok:
                break
            if step.action in ("click", "double_click", "triple_click", "right_click", "drag", "type", "hotkey", "scroll", "open_app"):
                break  # never blindly replay a mutating action even when wr.changed is False
            if wr.changed:
                break  # something happened; blind retry could double-trigger -> let the planner decide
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

    def _act(
        self,
        step: Step,
        hit: Hit | None,
        p: Perception | None,
        *,
        pinned_sess: BackgroundSession | None = None,
        start_rev: int | None = None,
    ) -> tuple[str, int | None]:
        a = step.action
        bundle = p.info.get("bundle", "") if p else ""
        if pinned_sess is not None:
            sess: BackgroundSession | None = pinned_sess
            in_bg = True
            self._assert_pinned_bg_session(sess, start_rev)
            inp = sess.input
        else:
            sess = self._require_live_bg_session()
            in_bg = sess is not None
            inp = sess.input if sess is not None else self.input

        def _guard_input() -> None:
            if in_bg and sess is not None:
                self._assert_pinned_bg_session(sess, start_rev)
            else:
                self.safety.check()

        if a in ("click", "double_click", "triple_click", "right_click"):
            n = hit.node if hit else None
            allow_ax_press = (not in_bg) or (sess is not None and sess.backend == "pid")
            if (allow_ax_press and a == "click" and self.cfg.prefer_ax_actions and n is not None
                    and n.role in PRESSABLE and "AXPress" in ax.actions_of(n)):
                _guard_input()
                if not ax.press(n):
                    raise RuntimeError("AXPress outcome unknown; refusing duplicate mouse click")
                self.safety.note_inject()
                return "ax-press", None
            _guard_input()
            count = {"double_click": 2, "triple_click": 3}.get(a, 1)
            btn = "right" if a == "right_click" else "left"
            inp.click(hit.x, hit.y, btn, count)
            return "mouse", None
        if a == "move":
            _guard_input()
            inp.move(hit.x, hit.y)
            return "move", None
        if a == "drag":
            x2, y2 = self._drag_dest(step, hit, p)
            target_bounds = p.screen_rect if (in_bg and p is not None) else virtual_screen()
            if not target_bounds.contains(x2, y2):
                raise ValueError(f"drag destination off-screen ({x2:.0f},{y2:.0f})")
            _guard_input()
            inp.drag(hit.x, hit.y, x2, y2, duration_ms=step.duration_ms)
            return "drag", None
        if a == "type":
            text = step.text or ""
            allow_ax_val = (not in_bg) or (sess is not None and sess.backend == "pid")
            if hit is not None:
                n = hit.node
                if (allow_ax_val and step.replace and self.cfg.prefer_ax_actions and n is not None and n.is_text_input
                        and not bundle.startswith(NO_AX_VALUE_BUNDLES)):
                    _guard_input()
                    if not ax.set_value(n, text) or ax.get_value_str(n) != text:
                        raise RuntimeError("AX value could not be verified; refusing duplicate input")
                    _guard_input()
                    ax.focus(n)
                    self.safety.note_inject()
                    return "ax-value", None
                _guard_input()
                inp.click(hit.x, hit.y)
                time.sleep(0.025)  # let focus land
            if step.replace:
                _guard_input()
                pid_sel = getattr(getattr(sess, "backend_obj", None), "pid", None) if (in_bg and sess is not None and sess.backend == "pid") else None
                if not (pid_sel and ax.press_menu_shortcut(pid_sel, ("cmd", "a"))):
                    inp.hotkey("cmd", "a")
                time.sleep(0.02)  # let Cmd+A settle before first typed/pasted char
            _guard_input()
            return "type-" + inp.type_text(text, self.cfg.paste_threshold_chars), None
        if a == "hotkey":
            _guard_input()
            if in_bg and sess is not None and sess.backend == "pid":
                pid_hk = getattr(getattr(sess, "backend_obj", None), "pid", None)
                if pid_hk and ax.press_menu_shortcut(pid_hk, step.keys):
                    self.safety.note_inject()
                    return "ax-menu-hotkey", None
            inp.hotkey(*step.keys)
            return "hotkey", None
        if a == "scroll":
            if hit is not None:
                x, y = hit.x, hit.y
            else:
                x, y = p.screen_rect.center
            dx = int(step.scroll_x if step.scroll_x else (step.dx or 0))
            _guard_input()
            inp.scroll(x, y, dy=int(step.scroll), dx=dx)
            return "scroll", None
        if a == "open_app":
            if in_bg and sess is not None:
                _guard_input()
                if sess.backend == "cdp":
                    if step.url:
                        sess.navigate(step.url)
                        return "cdp-goto", None
                    return "bg-cdp-active", None
                if sess.backend == "pid":
                    req_name = (step.text or "").strip()
                    req_norm = req_name.lower().removesuffix(".app").strip()
                    sess_norm = (sess.app or "").lower().removesuffix(".app").strip()
                    matches_app = getattr(getattr(sess, "backend_obj", None), "matches_app", None)
                    if (req_norm and req_norm != sess_norm
                            and not (callable(matches_app) and matches_app(req_name))):
                        raise ValueError(
                            f"open_app({req_name!r}) does not match active pid session app {sess.app!r}"
                        )
                    return "bg-pid-active", None
                raise ValueError(
                    f"open_app is not supported directly on {sess.backend!r} session; use GUI actions inside the session"
                )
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
            if step.action == "open_app" and step.text and not self.in_background:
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
        backend: str | None = None,
        preview: bool | None = None,
        url: str | None = None,
        app: str | None = None,
        headless: bool = False,
        cdp_port: int | None = None,
        vm_url: str | None = None,
        vm_name: str | None = None,
        vm_token: str | None = None,
        vm_allow_insecure_http: bool | None = None,
        virtual_display: bool = False,
        window_id: int | None = None,
    ) -> bool:
        """Pure-vision high-frequency RIL loop with automatic backend selection (cdp/pid/vm/desktop) and default HUD preview."""
        from .realtime import RealtimeEngine, auto_select_backend

        self.safety.reset()
        use_preview = self.cfg.realtime_preview if preview is None else bool(preview)

        choice = auto_select_backend(
            task,
            backend=backend,
            default_backend=self.cfg.realtime_backend,
            url=url,
            app=app,
            cdp_port=cdp_port,
            headless=headless,
            vm_url=vm_url,
            vm_name=vm_name,
            vm_token=vm_token,
            vm_allow_insecure_http=vm_allow_insecure_http,
            virtual_display=virtual_display,
            window_id=window_id,
            default_vm_url=self.cfg.vm_url,
            default_vm_name=self.cfg.vm_name,
            default_cdp_url=self.cfg.cdp_default_url,
            region=region,
            full=full,
        )
        be = choice.backend
        eff_url = choice.url or url
        eff_app = choice.app or app
        eff_vm_url = choice.vm_url
        eff_vm_name = choice.vm_name
        eff_vm_token = vm_token if vm_token is not None else self.cfg.vm_token
        eff_vm_allow_insecure = (
            self.cfg.vm_allow_insecure_http
            if vm_allow_insecure_http is None
            else bool(vm_allow_insecure_http)
        )

        if choice.auto:
            self.say(f"🧭 auto-backend: {be} ({choice.reason})")

        def _make_backend(target_be: str):
            if target_be == "cdp":
                from .cdp_live import CDPLiveSession
                return CDPLiveSession(
                    url=eff_url or self.cfg.cdp_default_url or "about:blank",
                    port=cdp_port,
                    headless=headless,
                    hide_window=(not headless),
                    jpeg_quality=self.cfg.realtime_jpeg_quality,
                    click_hold_ms=self.cfg.realtime_click_hold_ms,
                    reuse_managed_browser=self.cfg.cdp_reuse_browser,
                    managed_home=self.cfg.home,
                ), True
            if target_be == "pid":
                if not eff_app:
                    raise ValueError("--backend pid requires --app <AppName>")
                from .bg_macos import PidBackend
                return PidBackend(
                    eff_app,
                    click_hold_ms=self.cfg.realtime_click_hold_ms,
                    virtual_display=virtual_display,
                    window_id=window_id,
                ), True
            if target_be == "vm":
                from .vm_backend import VMClientBackend
                return VMClientBackend(
                    vm_url=eff_vm_url,
                    vm_name=eff_vm_name,
                    token=eff_vm_token,
                    jpeg_quality=self.cfg.realtime_jpeg_quality,
                    max_side=self.cfg.realtime_max_side,
                    click_hold_ms=self.cfg.realtime_click_hold_ms,
                    allow_insecure_http=eff_vm_allow_insecure,
                ), True
            if target_be == "desktop":
                return None, False
            raise ValueError(f"unsupported backend {target_be!r} (expected auto|desktop|cdp|pid|vm)")

        backend_ctx, background_mode = _make_backend(be)
        inp = self.input
        capture_fn = None
        navigate_fn = None

        if backend_ctx is not None:
            try:
                backend_ctx.__enter__()
                inp = backend_ctx.input
                capture_fn = backend_ctx.capture
                if be == "cdp" and hasattr(backend_ctx, "navigate"):
                    navigate_fn = backend_ctx.navigate
            except Exception as e:
                backend_ctx.__exit__(None, None, None)
                raise RuntimeError(
                    f"Isolated backend '{be}' failed to start ({e}); refusing to fall back to local desktop. "
                    "Pass --backend desktop explicitly if you want to operate on the local desktop."
                ) from e

        gate = _LiveTakeoverGate(backend_ctx, capture_fn, self.safety, backend_name=be)
        preview_client = None
        if use_preview:
            from .preview import PreviewClient
            preview_client = PreviewClient(
                on_stop=self.safety.kill,
                on_takeover=gate.takeover,
                on_resume=gate.resume,
                title=f"FastCUA [{be}]",
            )
            preview_client.start()
            if hasattr(preview_client, "watch_owner"):
                preview_client.watch_owner(self.cfg.preview_owner_pid)
            gate.preview = preview_client

        try:
            eng = RealtimeEngine(
                self.cfg,
                inp=inp,
                safety=self.safety,
                capture_fn=capture_fn,
                navigate_fn=navigate_fn,
                preview=preview_client,
                backend_name=be,
                background_mode=background_mode,
                takeover_gate=gate,
                verbose=self.verbose,
            )
            if hasattr(preview_client, "start_stream"):
                preview_client.start_stream(
                    backend_ctx, backend=be, fps=self.cfg.preview_fps,
                    revision=lambda: gate.rev,
                    capture_fn=lambda: eng._grab_frame(region=region, full=full),
                )
            res = eng.run(task, region=region, full=full, max_turns=max_turns, wait_change_ms=wait_change_ms)
            self.last_summary = res.summary
            return res.ok
        finally:
            gate.close()
            if preview_client is not None:
                preview_client.close()
            if backend_ctx is not None:
                backend_ctx.__exit__(None, None, None)

    def _run_realtime_in_session(self, task: str, sess: BackgroundSession) -> bool:
        from .realtime import RealtimeEngine

        if sess.stopped_by_user:
            self.close_session(reset_safety=False)
            raise Aborted("stopped from preview HUD")
        if not sess.is_alive():
            self.perc = None
            raise RuntimeError(
                f"Background session ({sess.backend}) is disconnected; refusing to fall back to local desktop"
            )
        if sess.paused:
            raise Aborted("background session is paused for user takeover; resume or stop before running realtime")

        class _SessionTakeoverAdapter:
            def __init__(self, bg_sess: BackgroundSession, safety: Safety) -> None:
                self._sess = bg_sess
                self._safety = safety

            @property
            def paused(self) -> bool:
                return bool(self._sess.paused)

            @property
            def rev(self) -> int:
                return int(self._sess.takeover_rev)

            def wait_until_resumed(self) -> None:
                if self._sess.paused:
                    resumed = self._sess.wait_until_resumed()
                    if self._sess.stopped_by_user or not resumed:
                        raise Aborted("stopped from preview HUD")
                self._safety.check()
                if not self._sess.is_alive():
                    raise RuntimeError(
                        f"Background session ({self._sess.backend}) disconnected during realtime run"
                    )

            def consume_resumed(self) -> bool:
                return self._sess.consume_user_intervened()

        self.safety.reset()
        with self._bg_safety_guard():
            eng = RealtimeEngine(
                self.cfg,
                inp=sess.input,
                safety=self.safety,
                capture_fn=sess.capture,
                navigate_fn=sess.navigate if sess.backend == "cdp" else None,
                preview=sess.preview,
                backend_name=sess.backend,
                background_mode=True,
                takeover_gate=_SessionTakeoverAdapter(sess, self.safety),
                verbose=self.verbose,
            )
            res = eng.run(task)
            self.last_summary = res.summary
            return res.ok

    def run(self, task: str, params: dict[str, str] | None = None, use_skills: bool = True,
            steps: list[Step] | None = None, replay_only: bool = False,
            realtime: bool = False) -> bool:
        if realtime:
            self._require_live_bg_session()
            if self.bg_session is not None:
                return self._run_realtime_in_session(task, self.bg_session)
            return self.run_realtime(task)
        self.safety.reset()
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
            bg_sess = self._require_live_bg_session()
            auto_route = (
                scripting.route_task(task)
                if (self.cfg.auto_script and bg_sess is None and steps is None and not replay_only)
                else None
            )
            # Lightweight bundle lookup first; avoid eager screenshot+AX when step 1 is open_app or auto-scripted
            from . import grounding as _g_mod
            match_score = 0.0
            if auto_route is not None:
                start_bundle = ""
                sk, params, match_score = self.skills.find_match(task, "", params) if use_skills else (None, params, 0.0)
            elif self.in_background and self.bg_session is not None:
                p = self.observe(fresh=True)
                start_bundle = p.info.get("bundle", f"fastcua.{self.bg_session.backend}")
                sk, params, match_score = self.skills.find_match(task, start_bundle, params) if use_skills else (None, params, 0.0)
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
                    if bg_sess is not None and not self.planner.ep.enabled:
                        skipped_route = scripting.route_task(task) if self.cfg.auto_script else None
                        if skipped_route is not None:
                            raise RuntimeError(
                                f"Active isolated {bg_sess.backend!r} session skips host S0 auto-script "
                                f"({skipped_route.category}); configure FASTCUA_PLANNER_MODEL to run inside the session, "
                                "or stop the session / pass --backend desktop for host scripting."
                            )
                    success = self._plan_loop(task, history, traj)
            fully_replayed = replay_stats[1] > 0 and replay_stats[0] == replay_stats[1]
            if success and traj and use_skills and not fully_replayed:
                self._save_skill(key, task, params, start_bundle, traj)
        except (Aborted, ScreenLockedError) as e:
            self.say(f"■ aborted: {e}")
            success = False
        except Exception as e:
            from .session import TakeoverResumed
            if isinstance(e, TakeoverResumed):
                self.say(f"⏸▶ paused for takeover and resumed ({e})")
                success = False
            else:
                raise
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
            try:
                r = self.execute(step, anchor, prefetch_next=has_next_target)
            except Exception as exc:
                from .session import TakeoverResumed
                if isinstance(exc, TakeoverResumed):
                    history.append("[USER_TAKEOVER] User took over during replay; re-inspect screen and re-plan.")
                    return False, i
                raise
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
            round_rev = self.bg_session.takeover_rev if self.bg_session is not None else None
            p = self.observe()
            t0 = time.monotonic()
            nodes = p.ax_nodes() if (p.has_custom_ax or ax.is_trusted()) else []
            sr = p.screen_rect
            summary = ax.summarize(nodes, clip=sr) if nodes else ""
            cur_ax_lines = summary.splitlines() if summary else []
            cur_bundle = p.info.get("bundle", "")
            ax_diff = self._ax_diff_text(prev_ax_lines, cur_ax_lines) if (prev_ax_lines is not None and cur_bundle == prev_bundle) else ""
            prev_ax_lines = cur_ax_lines
            prev_bundle = cur_bundle
            script_hint = ""
            if self.cfg.auto_script and not self.in_background:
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
                    sess_now = self.bg_session
                    if sess_now is not None and (
                        sess_now.paused
                        or sess_now.user_intervened
                        or (round_rev is not None and sess_now.takeover_rev != round_rev)
                    ):
                        self._wait_if_paused(sess_now, raise_if_intervened=False)
                        sess_now.consume_user_intervened()
                        note = (
                            "[USER_TAKEOVER] User took over while planning; "
                            "discarding stale 'done' decision and re-observing."
                        )
                        history.append(note)
                        last_turn_results = [note]
                        self.perc = None
                        force_vision = True
                        continue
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
                try:
                    r = self.execute(st, prefetch_next=(has_next_target or need_next_round))
                except Exception as exc:
                    from .session import TakeoverResumed
                    if isinstance(exc, TakeoverResumed):
                        note = (
                            "[USER_TAKEOVER] User manually took over, operated the app, and handed control back. "
                            "Re-inspect the current screen and plan the next step."
                        )
                        history.append(note)
                        turn_results.append(note)
                        all_ok = False
                        force_vision = True
                        self.perc = None
                        break
                    raise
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
                    sess_now = self.bg_session
                    if sess_now is not None and (
                        sess_now.paused
                        or sess_now.user_intervened
                        or (round_rev is not None and sess_now.takeover_rev != round_rev)
                    ):
                        self._wait_if_paused(sess_now, raise_if_intervened=False)
                        sess_now.consume_user_intervened()
                        note = (
                            "[USER_TAKEOVER] User took over during final step; "
                            "discarding stale 'done' decision and re-observing."
                        )
                        history.append(note)
                        last_turn_results = [note]
                        self.perc = None
                        force_vision = True
                        continue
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
