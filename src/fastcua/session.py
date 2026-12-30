"""Persistent non-intrusive background session manager for Agent-as-L2 mode.

Connects CDPLiveSession / PidBackend / VMClientBackend and the floating top-right
PreviewClient HUD to Agent.observe / Agent.execute / daemon / MCP without requiring an
external FASTCUA_PLANNER_MODEL API key.
"""
from __future__ import annotations

import inspect
import threading
import time
from typing import Any, Callable
from urllib.parse import urlsplit
import uuid

from . import ax
from .config import Config
from .geometry import Frame


class WindowImageUnavailable(RuntimeError):
    """A bound PID window still exists, but macOS cannot supply its pixels."""


class TakeoverResumed(Exception):
    """Raised when user paused for manual takeover and handed control back; caller must re-observe and re-plan."""


class BackgroundSession:
    """Manages an isolated background execution backend and optional PiP preview HUD."""

    def __init__(
        self,
        *,
        backend: str,
        backend_obj: Any,
        cfg: Config,
        preview: Any = None,
        url: str | None = None,
        app: str | None = None,
        headless: bool = False,
        hide_window: bool = False,
        cdp_port: int | None = None,
        virtual_display: bool = False,
        vm_url: str | None = None,
        vm_name: str | None = None,
        vm_token: str | None = None,
        vm_allow_insecure_http: bool = False,
        on_user_stop: Callable[[], None] | None = None,
    ) -> None:
        self.session_id = uuid.uuid4().hex[:12]
        self.backend = backend
        self.backend_obj = backend_obj
        self.cfg = cfg
        self.preview = preview
        self.preview_requested = preview is not None
        self.url = url
        self.app = app
        self.headless = bool(headless)
        self.hide_window = bool(hide_window)
        self.cdp_port = cdp_port
        self.virtual_display = bool(virtual_display)
        self.vm_url = vm_url
        self.vm_name = vm_name
        self._vm_token = (vm_token or "").strip() or None
        self.vm_allow_insecure_http = bool(vm_allow_insecure_http)
        self._on_user_stop = on_user_stop
        self.started_at = time.monotonic()
        self.step_count = 0
        self.stopped_by_user = False
        self.paused = False
        self._resuming = False
        self._resume_error = None
        self._resume_gen = 0
        self.user_intervened = False
        self.takeover_rev = 0
        self.resume_seq = 0
        self._waiter_gen = 0
        self._resume_event = threading.Event()
        self._resume_event.set()
        self._mirror_thread: threading.Thread | None = None
        self._mirror_gen = 0
        self._closed = False
        self._lock = threading.RLock()
        self._io_lock = threading.RLock()
        self._state_cond = threading.Condition(self._lock)

    @property
    def rev(self) -> int:
        return self.takeover_rev

    def _handle_stop(self, *, notify: bool = True) -> None:
        with self._state_cond:
            if self._closed or self.stopped_by_user:
                return
            self.stopped_by_user = True
            self._resuming = False
            self._resume_gen += 1
            self.takeover_rev += 1
            self._resume_event.set()
            self._state_cond.notify_all()
        if notify and self._on_user_stop is not None:
            try:
                self._on_user_stop()
            except Exception:
                pass

    @classmethod
    def start_from_options(
        cls,
        cfg: Config,
        *,
        task: str = "",
        window_id: int | None = None,
        backend: str | None = None,
        url: str | None = None,
        app: str | None = None,
        headless: bool | None = None,
        cdp_port: int | None = None,
        virtual_display: bool = False,
        vm_url: str | None = None,
        vm_name: str | None = None,
        vm_token: str | None = None,
        vm_allow_insecure_http: bool | None = None,
        preview: bool | None = None,
        on_user_stop: Callable[[], None] | None = None,
        default_to_cdp: bool = False,
        force_reload: bool = False,
    ) -> "BackgroundSession | None":
        from .realtime import BackendChoice, auto_select_backend

        # Pass headless=bool(headless is True) so headless=None doesn't collide with pid/vm flags.
        choice = auto_select_backend(
            task,
            backend=backend,
            default_backend=cfg.realtime_backend,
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
            default_vm_url=cfg.vm_url,
            default_vm_name=cfg.vm_name,
            default_cdp_url=cfg.cdp_default_url,
        )
        if (
            default_to_cdp
            and choice.backend == "desktop"
            and (backend or "").strip().lower() in ("", "auto")
        ):
            choice = BackendChoice("cdp", url=url or cfg.cdp_default_url, reason="default_to_cdp", auto=True)

        be = choice.backend
        if be == "desktop":
            return None

        eff_url = choice.url or url
        eff_app = choice.app or app
        eff_vm_url = choice.vm_url
        eff_vm_name = choice.vm_name
        eff_vm_token = vm_token if vm_token is not None else cfg.vm_token
        eff_vm_allow_insecure = (
            cfg.vm_allow_insecure_http
            if vm_allow_insecure_http is None
            else bool(vm_allow_insecure_http)
        )
        if be == "cdp":
            if headless is None:
                eff_headless, eff_hide_window = False, True
            elif headless:
                eff_headless, eff_hide_window = True, False
            else:
                eff_headless, eff_hide_window = False, False
        else:
            eff_headless, eff_hide_window = False, False

        if be == "cdp":
            from .cdp_live import CDPLiveSession

            backend_obj = CDPLiveSession(
                url=eff_url or cfg.cdp_default_url or "about:blank",
                port=cdp_port,
                headless=eff_headless,
                hide_window=eff_hide_window,
                jpeg_quality=cfg.realtime_jpeg_quality,
                click_hold_ms=cfg.realtime_click_hold_ms,
                reuse_managed_browser=cfg.cdp_reuse_browser,
                managed_home=cfg.home,
                force_reload=force_reload,
            )
        elif be == "pid":
            if not eff_app:
                raise ValueError("--backend pid requires --app <AppName>")
            from .bg_macos import PidBackend

            backend_obj = PidBackend(
                eff_app,
                click_hold_ms=cfg.realtime_click_hold_ms,
                virtual_display=virtual_display,
                window_id=window_id,
            )
        elif be == "vm":
            from .vm_backend import VMClientBackend

            backend_obj = VMClientBackend(
                vm_url=eff_vm_url,
                vm_name=eff_vm_name,
                token=eff_vm_token,
                jpeg_quality=cfg.realtime_jpeg_quality,
                max_side=cfg.realtime_max_side,
                click_hold_ms=cfg.realtime_click_hold_ms,
                allow_insecure_http=eff_vm_allow_insecure,
            )
        else:
            raise ValueError(f"unsupported backend {be!r} (expected auto|desktop|cdp|pid|vm)")

        try:
            if hasattr(backend_obj, "__enter__"):
                backend_obj.__enter__()
            elif hasattr(backend_obj, "start"):
                backend_obj.start()
        except Exception as e:
            try:
                if hasattr(backend_obj, "__exit__"):
                    backend_obj.__exit__(None, None, None)
                elif hasattr(backend_obj, "close"):
                    backend_obj.close()
            except Exception:
                pass
            raise RuntimeError(
                f"Isolated backend '{be}' failed to start ({e}); refusing to fall back to local desktop. "
                "Pass --backend desktop explicitly if you want to operate on the local desktop."
            ) from e

        sess = cls(
            backend=be,
            backend_obj=backend_obj,
            cfg=cfg,
            url=eff_url or (cfg.cdp_default_url if be == "cdp" else None),
            app=eff_app,
            headless=eff_headless,
            hide_window=eff_hide_window,
            cdp_port=getattr(backend_obj, "port", cdp_port),
            virtual_display=virtual_display,
            vm_url=eff_vm_url,
            vm_name=eff_vm_name,
            vm_token=eff_vm_token if be == "vm" else None,
            vm_allow_insecure_http=eff_vm_allow_insecure if be == "vm" else False,
            on_user_stop=on_user_stop,
        )

        use_preview = cfg.realtime_preview if preview is None else bool(preview)
        try:
            frame = sess.initial_frame()
        except Exception as e:
            sess.close()
            raise RuntimeError(
                f"Isolated backend '{be}' failed initial frame capture ({e}); refusing to mark session ready."
            ) from e
        sess.preview_requested = use_preview
        if use_preview and frame is not None:
            sess.ensure_preview(True, owner_pid=cfg.preview_owner_pid)
        try:
            sess.push_preview(frame, status="ready")
        except Exception:
            pass

        return sess

    @property
    def input(self):
        return self.backend_obj.input

    def _owner_exited(self, preview) -> None:
        # Closing the caller's HUD must not send STOP or close a shared browser.
        with self._lock:
            if self.preview is not preview:
                return
            self.preview = None
        preview.close()

    def ensure_preview(self, want_preview: bool, *, owner_pid: int | None = None) -> None:
        with self._lock:
            if self._closed:
                return
            self.preview_requested = want_preview
            if want_preview:
                if self.preview is not None and (
                    getattr(self.preview, "exhausted", False) is True
                    or (owner_pid and getattr(self.preview, "owner_pid", owner_pid) != owner_pid)
                ):
                    self.preview.close()
                    self.preview = None
                if self.preview is None:
                    from .preview import PreviewClient

                    pc = PreviewClient(
                        on_stop=self._handle_stop,
                        on_takeover=self.takeover,
                        on_resume=self.resume,
                        title=f"FastCUA [{self.backend}]",
                    )
                    if pc.start():
                        self.preview = pc
                        if hasattr(pc, "watch_owner"):
                            pc.watch_owner(owner_pid, self._owner_exited)
                        if hasattr(pc, "start_stream"):
                            pc.start_stream(self.backend_obj, backend=self.backend,
                                            fps=self.cfg.preview_fps, revision=lambda: self.rev)
                        if self.paused:
                            pc.set_paused(True)
            elif self.preview is not None:
                try:
                    self.preview.close()
                except Exception:
                    pass
                self.preview = None

    def _paused_mirror_loop(self, gen: int | None = None) -> None:
        missing_checks = 0
        while not self._closed and self.paused and not self.stopped_by_user:
            if gen is not None and self._mirror_gen != gen:
                break
            if not self.is_alive():
                # A vanished target is not an explicit stop. Wake waiters and
                # dispose of resources, but leave the dead binding on the agent.
                self.close(mirror_gen=gen)
                break
            has_win = getattr(self.backend_obj, "has_live_window", None)
            if callable(has_win):
                try:
                    if not has_win():
                        missing_checks += 1
                        if missing_checks >= 2:
                            self.close(mirror_gen=gen)
                            break
                        time.sleep(0.15)
                        continue
                    missing_checks = 0
                except Exception:
                    pass
            if self._resuming or self.preview is None or getattr(self.preview, "streaming", False):
                # The independent stream stays live during takeover.
                time.sleep(0.3)
                continue
            try:
                frame, _ = self.capture_for_preview()
                self.push_preview(frame, status="user takeover")
            except Exception:
                pass
            for _ in range(2):
                if self._closed or not self.paused or self.stopped_by_user or (gen is not None and self._mirror_gen != gen):
                    break
                time.sleep(0.1)

    def takeover(self) -> bool:
        with self._state_cond:
            if self._closed or self.stopped_by_user or (self.paused and not self._resuming):
                return False
            self.paused = True
            self._resuming = False
            self.user_intervened = True
            self.takeover_rev += 1
            self._resume_gen += 1
            self._resume_event.clear()
            self._mirror_gen += 1
            gen = self._mirror_gen
            obj = self.backend_obj
            prev = self.preview
            self._state_cond.notify_all()
        if prev is not None:
            try:
                prev.set_paused(True)
            except Exception:
                pass
        reveal = getattr(obj, "reveal_for_user", None)
        if callable(reveal):
            try:
                reveal()
            except Exception:
                pass
        t = threading.Thread(target=self._paused_mirror_loop, args=(gen,), daemon=True, name="fc-bg-mirror")
        self._mirror_thread = t
        t.start()
        return True

    def resume(self) -> bool:
        with self._state_cond:
            if self._closed or self.stopped_by_user or not self.paused or self._resuming:
                return False
            self._resuming = True
            self._resume_gen += 1
            start_rev = self.takeover_rev
            start_gen = self._resume_gen
            obj = self.backend_obj
            prev = self.preview
        try:
            hide_fn = getattr(obj, "hide_for_background", None)
            if callable(hide_fn):
                hide_fn()
            frame, _ = self.capture()
        except Exception as exc:
            with self._state_cond:
                if self._resume_gen == start_gen:
                    self._resume_error = type(exc).__name__
                    self._resuming = False
                    self._state_cond.notify_all()
            raise
        try:
            self.push_preview(frame, status="resumed")
        except Exception:
            pass
        with self._state_cond:
            if (
                self._closed
                or self.stopped_by_user
                or not self.paused
                or not self._resuming
                or self.takeover_rev != start_rev
                or self._resume_gen != start_gen
            ):
                if self._resume_gen == start_gen:
                    self._resuming = False
                    self._state_cond.notify_all()
                return False
            # Keep monitoring while the resume capture can still fail.
            self._mirror_gen += 1
            self.paused = False
            self._resuming = False
            self._resume_error = None
            self.resume_seq += 1
            self._resume_event.set()
            self._state_cond.notify_all()
        if prev is not None:
            try:
                prev.set_paused(False)
            except Exception:
                pass
        return True

    def wait_for_resume_event(self, *, timeout_s: float | None = None, only_if_paused: bool = False) -> str:
        with self._state_cond:
            if self._closed or self.stopped_by_user:
                return "stopped"
            if not self.paused and self.user_intervened:
                return "resumed"
            if only_if_paused and not self.paused:
                return "resumed"
            self._waiter_gen += 1
            my_gen = self._waiter_gen
            start_seq = self.resume_seq
            self._state_cond.notify_all()
            deadline = None if timeout_s is None else (time.monotonic() + max(0.0, float(timeout_s)))
            while True:
                if self._closed or self.stopped_by_user:
                    return "stopped"
                if self._waiter_gen != my_gen:
                    return "replaced"
                if self.resume_seq > start_seq and not self.paused:
                    return "resumed"
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        return "timeout"
                    slice_s = min(0.25, rem)
                else:
                    slice_s = 0.25
                self._state_cond.wait(timeout=slice_s)

    def wait_until_resumed(self, timeout_s: float | None = None) -> bool:
        deadline = None if timeout_s is None else (time.monotonic() + max(0.0, float(timeout_s)))
        while True:
            if self._closed or self.stopped_by_user:
                return False
            if not self.paused or self._resume_event.is_set():
                return True
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                slice_s = min(0.2, rem)
            else:
                slice_s = 0.2
            self._resume_event.wait(timeout=slice_s)

    def consume_user_intervened(self) -> bool:
        with self._lock:
            val = self.user_intervened
            self.user_intervened = False
            return val

    def initial_frame(self) -> Frame | None:
        deadline = time.monotonic() + 0.5
        while True:
            try:
                return self.capture()[0]
            except WindowImageUnavailable:
                if self.backend != "pid" or not self.is_alive():
                    raise
                if self.ax_nodes():
                    return None  # Only observe may report AX without pixels.
                # A newly registered window can precede both pixels and AX.
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)

    def capture_for_preview(self) -> tuple[Frame, dict]:
        with self._lock:
            if self._closed:
                raise RuntimeError("BackgroundSession is closed")
            backend = self.backend
            paused = self.paused
            obj = self.backend_obj
        if backend == "cdp" and paused and hasattr(obj, "capture_for_preview"):
            return obj.capture_for_preview()
        return self.capture()

    def capture(self) -> tuple[Frame, dict]:
        with self._lock:
            if self._closed:
                raise RuntimeError("BackgroundSession is closed")
            backend = self.backend
            obj = self.backend_obj
            cur_url = self.url
            app_name = self.app
            vm_name = self.vm_name
            vm_url = self.vm_url
        with self._io_lock:
            frame, info = obj.capture()
        out = dict(info or {})
        out.setdefault("backend", backend)
        out.setdefault("window_rect", frame.screen_rect)
        if backend == "cdp":
            out.setdefault("app", "Chrome (CDP)")
            out.setdefault("bundle", "fastcua.cdp")
            out.setdefault("window_title", "")
            out.setdefault("url", cur_url or "")
            if out.get("url"):
                with self._lock:
                    self.url = str(out["url"])
        elif backend == "pid":
            out.setdefault("app", app_name or "")
            out.setdefault("bundle", "")
            out.setdefault("window_title", "")
        elif backend == "vm":
            out.setdefault("app", "VM")
            out.setdefault("bundle", "fastcua.vm")
            out.setdefault("window_title", vm_name or vm_url or "VM")
        return frame, out

    def ax_nodes(self) -> list[ax.AXNode]:
        with self._lock:
            if self._closed:
                return []
            backend = self.backend
            obj = self.backend_obj
            cfg = self.cfg
        with self._io_lock:
            if backend == "cdp":
                return obj.dom_ax_nodes()
            if backend == "pid":
                root = obj.ax_window()
                if root is not None:
                    return list(ax.walk(root, max_nodes=cfg.ax_max_nodes, time_budget_s=cfg.ax_time_budget_s))
            return []

    def page_text(self) -> str:
        with self._lock:
            if self._closed:
                return ""
            backend = self.backend
            obj = self.backend_obj
        with self._io_lock:
            if backend == "cdp" and hasattr(obj, "page_text"):
                return obj.page_text()
            return ""

    def navigate(self, url: str, timeout_s: float = 10.0, *, force_reload: bool = False) -> None:
        target = (url or "").strip()
        sp = urlsplit(target)
        if sp.scheme.lower() not in ("http", "https") or not sp.netloc:
            raise ValueError(f"invalid navigation URL: {url!r}")
        with self._lock:
            if self._closed:
                raise RuntimeError("BackgroundSession is closed")
            revision = self.takeover_rev
            if self.backend != "cdp":
                raise RuntimeError(f"navigate/goto is only supported on cdp backend (got {self.backend!r})")
            obj = self.backend_obj
        nav_fn = obj.navigate
        supports_force = False
        try:
            sig = inspect.signature(nav_fn)
            supports_force = "force_reload" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            supports_force = False
        with self._io_lock:
            with self._lock:
                if self._closed or self.stopped_by_user or self.paused or revision != self.takeover_rev:
                    raise TakeoverResumed("navigation cancelled after stop or user takeover")
            if supports_force:
                nav_fn(target, timeout_s=timeout_s, force_reload=force_reload)
            else:
                nav_fn(target, timeout_s=timeout_s)
        with self._lock:
            self.url = target

    def push_preview(
        self,
        frame: Frame | None,
        *,
        cursor_xy: tuple[float, float] | None = None,
        click: bool = False,
        status: str = "",
        latency_ms: float = 0.0,
        bump_step: bool = False,
    ) -> bool:
        with self._lock:
            if bump_step:
                self.step_count += 1
            if self._closed or self.preview is None or frame is None:
                return False
            prev = self.preview
            step_cnt = self.step_count
            backend = self.backend
        jpg = None
        if not getattr(prev, "streaming", False):
            vis = frame.resized(640) if max(frame.width, frame.height) > 640 else frame
            jpg = vis.encode_jpeg(75)
        norm_cur: tuple[float, float] | None = None
        if cursor_xy is not None:
            sr = frame.screen_rect
            rx = max(0.0, min(1.0, (float(cursor_xy[0]) - sr.x) / max(1.0, sr.w)))
            ry = max(0.0, min(1.0, (float(cursor_xy[1]) - sr.y) / max(1.0, sr.h)))
            norm_cur = (rx, ry)
        return bool(
            prev.update(
                jpg,
                cursor=norm_cur,
                click=click,
                status=status,
                turn=step_cnt,
                latency_ms=latency_ms,
                backend=backend,
                paused=None,
            )
        )

    def is_alive(self) -> bool:
        if self._closed or self.stopped_by_user:
            return False
        fn = getattr(self.backend_obj, "is_alive", None)
        if callable(fn):
            try:
                return bool(fn())
            except Exception:
                return False
        return True

    def info_dict(self) -> dict[str, Any]:
        preview = self.preview
        diagnostics = getattr(preview, "diagnostics", None)
        hud = diagnostics() if callable(diagnostics) else {"alive": preview is not None}
        return {
            "session_id": self.session_id,
            "alive": self.is_alive(),
            "backend": self.backend,
            "url": self.url,
            "app": self.app,
            "headless": self.headless if self.backend == "cdp" else False,
            "hide_window": self.hide_window if self.backend == "cdp" else False,
            "cdp_port": getattr(self.backend_obj, "port", self.cdp_port) if self.backend == "cdp" else None,
            "virtual_display": self.virtual_display if self.backend == "pid" else False,
            "vm_url": self.vm_url,
            "vm_name": self.vm_name,
            "preview": hud["alive"],
            "preview_stats": hud,
            "resume_error": self._resume_error,
            "window_id": getattr(self.backend_obj, "window_id", None) if self.backend == "pid" else None,
            "capture_ms": getattr(self.backend_obj, "capture_ms", None) if self.backend == "pid" else None,
            "capture_error": getattr(self.backend_obj, "capture_error", None) if self.backend == "pid" else None,
            "ax_only": self.backend == "pid" and bool(getattr(self.backend_obj, "image_unavailable", False)),
            "paused": self.paused,
            "user_intervened": self.user_intervened,
            "takeover_rev": self.takeover_rev,
            "resume_seq": self.resume_seq,
            "step_count": self.step_count,
            "uptime_s": round(time.monotonic() - self.started_at, 2),
            "stopped_by_user": self.stopped_by_user,
        }

    def close(self, *, terminate_browser: bool | None = None, mirror_gen: int | None = None) -> None:
        with self._state_cond:
            if mirror_gen is not None and (mirror_gen != self._mirror_gen or not self.paused):
                return
            if self._closed:
                return
            self._closed = True
            self.takeover_rev += 1
            self.paused = False
            self._resume_event.set()
            self._state_cond.notify_all()
            prev = self.preview
            self.preview = None
            obj = self.backend_obj
        if prev is not None:
            try:
                prev.close()
            except Exception:
                pass
        if obj is not None:
            try:
                if self.backend == "cdp" and hasattr(obj, "close"):
                    close_fn = obj.close
                    supports_term = False
                    try:
                        sig = inspect.signature(close_fn)
                        supports_term = "terminate_browser" in sig.parameters or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                        )
                    except (TypeError, ValueError):
                        supports_term = False
                    if supports_term:
                        close_fn(terminate_browser=terminate_browser)
                        return
                if hasattr(obj, "__exit__"):
                    obj.__exit__(None, None, None)
                elif hasattr(obj, "close"):
                    obj.close()
            except Exception:
                pass

    def __enter__(self) -> "BackgroundSession":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
