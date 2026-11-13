"""Main control loop: L0 skill replay → L1 grounding → L2 planning, with verification at every step."""
from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass, field

from . import ax
from .actions import Input
from .capture import capture, frontmost_window, monitors, virtual_screen
from .config import Config
from .geometry import Frame, Rect
from .grounding import Grounder, Hit, Perception
from .plan import Planner, Step
from .safety import Aborted, Safety, looks_dangerous
from .skills import Anchor, Skill, SkillStep, SkillStore, fill, normalize_task, templatize
from .stability import diff, thumb, wait_change_and_settle
from .telemetry import RunLog

PRESSABLE = {"AXButton", "AXMenuItem", "AXMenuBarItem", "AXCheckBox", "AXRadioButton", "AXPopUpButton",
             "AXLink", "AXTab", "AXTabButton", "AXDisclosureTriangle", "AXMenuButton", "AXSegment"}
# AXValue writes may not fire JS input events in web/electron fields -> use real typing there
NO_AX_VALUE_BUNDLES = ("com.google.Chrome", "com.apple.Safari", "org.mozilla.firefox", "com.microsoft.edgemac",
                       "com.tinyspeck.slackmacgap", "com.microsoft.VSCode", "com.electron")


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


class Agent:
    def __init__(self, cfg: Config | None = None, verbose: bool = True, warmup: bool = False):
        self.cfg = cfg or Config()
        c = self.cfg
        self.safety = Safety(c.failsafe_corner, c.pause_on_user_input, c.confirm_dangerous)
        self.input = Input(c.click_hold_ms, on_inject=self.safety.note_inject)
        self.grounder = Grounder(c)
        self.planner = Planner(c.planner, c.planner_max_side)
        self.skills = SkillStore(c.skills_dir)
        self.perc: Perception | None = None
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
        self.planner = Planner(cfg.planner, cfg.planner_max_side)
        self.skills = SkillStore(cfg.skills_dir)

    def _warmup(self) -> None:
        """Warm Vision OCR (both fast and accurate models) in the background once at daemon start."""
        import numpy as np
        from . import ocr
        from .geometry import Frame
        from .grounding import _pool
        dummy = Frame(np.full((64, 256, 3), 255, np.uint8), 0, 0, 1.0)
        _pool.submit(lambda: ocr.recognize(dummy, ("en-US",), False))
        _pool.submit(lambda: ocr.recognize(dummy, self.cfg.ocr_languages, True))

    def say(self, *a):
        if self.verbose:
            print(*a, flush=True)

    def observe(self, fresh: bool = False, ax_on: bool = True, ocr_on: bool = False,
                ocr_accurate: bool | None = None) -> Perception:
        if fresh or self.perc is None:
            self.perc = Perception(self.cfg).prefetch(ax_on=ax_on, ocr_on=False)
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
    ) -> tuple[bool, Perception]:
        from . import ocr
        deadline = time.monotonic() + max(0.05, min(timeout_s, 30.0))
        prev_ocr_t = thumb(initial.frame) if (skip_initial and initial is not None) else None
        last_ocr_found = False
        cur = None if skip_initial else initial
        if skip_initial:
            time.sleep(0.08)
        while True:
            if cur is None:
                cur = Perception(self.cfg).prefetch(ax_on=ax_on, ocr_on=False)
            found = cur.has_text(val, allow_ocr=False)
            if not found:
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
            time.sleep(0.08)
            cur = None

    # ------------------------------------------------------------------ step execution
    def execute(self, step: Step, anchor: Anchor | None = None, *,
                prefetch_next: bool = True, prefetch_ocr: bool = False,
                ocr_accurate: bool | None = None) -> StepResult:
        t_all = time.monotonic()
        tm: dict[str, float] = {}
        pre_rect, pre_info = frontmost_window()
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
        flagged = step.dangerous or (step.action in ("click", "double_click") and looks_dangerous(step.label, step.target))
        if not self.safety.approve(step.describe(), flagged):
            return StepResult(False, step, "rejected by user")

        exp_type = (step.expect or {}).get("type", "changes")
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
                p = self.observe(fresh=attempt > 0, ax_on=step.needs_target)
                region = p.frame.screen_rect
                baseline = thumb(p.frame)
            hit = None
            if step.needs_target:
                t0 = time.monotonic()
                if anchor is not None and attempt == 0:
                    hit = self.skills.locate(anchor, step, p)
                if hit is None:
                    hit = self.grounder.locate(step, p)
                if hit is None and attempt == 0:
                    p = self.observe(fresh=True, ax_on=True)  # screen may have been stale
                    hit = self.grounder.locate(step, p)
                    region = p.frame.screen_rect
                    baseline = thumb(p.frame)
                tm["locate_ms"] = (time.monotonic() - t0) * 1000
                if hit is None:
                    last = StepResult(False, step, "target not found", timings=tm, before=p)
                    continue
                if not virtual_screen().contains(hit.x, hit.y):
                    last = StepResult(False, step, f"target off-screen ({hit.x:.0f},{hit.y:.0f})", timings=tm, before=p)
                    continue

            t0 = time.monotonic()
            try:
                method = self._act(step, hit, p, force_mouse)
            except Aborted:
                raise
            except Exception as e:
                last = StepResult(False, step, f"action error: {e}", hit=hit, timings=tm, before=p)
                continue
            tm["act_ms"] = (time.monotonic() - t0) * 1000

            t_wait = time.monotonic()
            # ---- conditional wait ----
            if step.action == "wait_for":
                val = str((step.expect or {}).get("value") or step.label or "")
                appear = exp_type != "text_disappears"
                try:
                    timeout_s = float((step.expect or {}).get("timeout_s") or step.text or 5.0)
                except ValueError:
                    timeout_s = 5.0
                if val:
                    ok, after = self._poll_for_text(val, appear, timeout_s, ax_on=(prefetch_next or True))
                    why = "verified" if ok else f"timeout waiting for {val!r}"
                else:
                    after = self.observe(fresh=True, ax_on=prefetch_next, ocr_on=prefetch_ocr, ocr_accurate=ocr_accurate)
                    ok, why = True, "ok"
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
                win_rect = self._wait_app(step.text or "")
                if exp_type == "none":
                    time.sleep(0.06)
                    if prefetch_next or prefetch_ocr:
                        self.observe(fresh=True, ax_on=prefetch_next, ocr_on=prefetch_ocr, ocr_accurate=ocr_accurate)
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
                    time.sleep(0.04 if (prefetch_next or prefetch_ocr) else 0.025)
                if prefetch_next or prefetch_ocr:
                    self.observe(fresh=True, ax_on=prefetch_next, ocr_on=prefetch_ocr, ocr_accurate=ocr_accurate)
                else:
                    self.perc = None
                tm["settle_ms"] = (time.monotonic() - t_wait) * 1000
                tm["verify_ms"] = 0.0
                tm["total_ms"] = (time.monotonic() - t_all) * 1000
                last = StepResult(True, step, "ok", hit, method, tm, p)
                break

            # ---- wait: frame diff instead of sleep ----
            wr = wait_change_and_settle(
                lambda: capture(region), baseline,
                change_timeout_s=self.cfg.change_timeout_s,
                settle_ms=self.cfg.settle_ms, poll_ms=self.cfg.poll_ms, threshold=self.cfg.diff_threshold,
                max_total_s=self.cfg.open_app_max_settle_s if step.action == "open_app" else self.cfg.max_settle_s,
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
            ok, why = self._verify(step, wr.changed, after)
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

    def _act(self, step: Step, hit: Hit | None, p: Perception | None, force_mouse: bool) -> str:
        a = step.action
        bundle = p.info.get("bundle", "") if p else ""
        if a in ("click", "double_click", "right_click"):
            n = hit.node if hit else None
            if (a == "click" and not force_mouse and self.cfg.prefer_ax_actions and n is not None
                    and n.role in PRESSABLE and "AXPress" in ax.actions_of(n) and ax.press(n)):
                self.safety.note_inject()
                return "ax-press"
            self.safety.check()
            self.input.click(hit.x, hit.y, "right" if a == "right_click" else "left", 2 if a == "double_click" else 1)
            return "mouse"
        if a == "type":
            text = step.text or ""
            if hit is not None:
                n = hit.node
                if (step.replace and self.cfg.prefer_ax_actions and n is not None and n.is_text_input
                        and not bundle.startswith(NO_AX_VALUE_BUNDLES)):
                    if ax.set_value(n, text) and ax._attr(n.element, "AXValue") == text:
                        ax.focus(n)
                        return "ax-value"
                self.safety.check()
                self.input.click(hit.x, hit.y)
                time.sleep(0.03)  # let focus land
            if step.replace:
                self.input.hotkey("cmd", "a")
                time.sleep(0.025)  # let Cmd+A settle before first typed/pasted char
            return "type-" + self.input.type_text(text, self.cfg.paste_threshold_chars)
        if a == "hotkey":
            self.input.hotkey(*step.keys)
            return "hotkey"
        if a == "scroll":
            if hit is not None:
                x, y = hit.x, hit.y
            else:
                x, y = p.frame.screen_rect.center
            self.input.scroll(x, y, step.scroll or -5)
            return "scroll"
        if a == "open_app":
            cmd = ["open", "-a", step.text or ""]
            if step.url:
                cmd.append(step.url)
            subprocess.run(cmd, check=True, capture_output=True, timeout=10)
            return "open-app"
        if a == "wait":
            try:
                time.sleep(min(float(step.text or 1), 5))
            except ValueError:
                time.sleep(1)
            return "wait"
        if a == "wait_for":
            return "wait-for"
        raise ValueError(f"unsupported action {a}")

    def _wait_app(self, name: str, timeout: float = 6.0) -> Rect:
        t0 = time.monotonic()
        matched_since: float | None = None
        while time.monotonic() - t0 < timeout:
            r, info = frontmost_window()
            if _matches_app(name, info.get("app", ""), info.get("bundle", "")):
                if r is not None:
                    return r
                if matched_since is None:
                    matched_since = time.monotonic()
                elif time.monotonic() - matched_since >= 0.6:
                    return virtual_screen()
            else:
                matched_since = None
            time.sleep(0.05)
        r, _ = frontmost_window()
        return r or virtual_screen()

    def _verify(self, step: Step, changed: bool, after: Perception) -> tuple[bool, str]:
        e = step.expect or {}
        typ, val = e.get("type", "changes"), str(e.get("value") or "")
        if typ == "text_appears" and val:
            if after.has_text(val):
                return True, "verified"
            timeout_s = float(e.get("timeout_s") or 0.3)
            ok, after2 = self._poll_for_text(val, True, timeout_s, initial=after, ax_on=True, skip_initial=True)
            self.perc = after2
            return (True, "verified (late)") if ok else (False, f"expected text {val!r} not found")
        if typ == "text_disappears" and val:
            if not after.has_text(val):
                return True, "verified"
            if e.get("timeout_s"):
                ok, after2 = self._poll_for_text(val, False, float(e["timeout_s"]), initial=after, ax_on=True, skip_initial=True)
                self.perc = after2
                return (True, "verified (late)") if ok else (False, f"text {val!r} still present")
            return False, f"text {val!r} still present"
        if typ == "changes":
            if step.action == "open_app" and step.text:
                app, bundle = _frontmost()
                q = step.text.lower().replace(".app", "")
                if q and q not in app.lower() and q not in bundle.lower():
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
        self.say(f"  {mark} {r.step.describe():<40} via {r.method or '-':<12} [{src}] {r.msg}  ({', '.join(parts)} ms)")
        if self.log:
            self.log.log({"event": "step", "ok": r.ok, "step": r.step.to_dict(), "method": r.method, "msg": r.msg,
                          "hit": None if not r.hit else {"x": r.hit.x, "y": r.hit.y, "src": r.hit.source,
                                                           "conf": r.hit.conf, "detail": r.hit.detail},
                          "timings": t, "shot": self.log.shot(r.before.frame if r.before else None, r.step.action)})

    # ------------------------------------------------------------------ task loop
    def run(self, task: str, params: dict[str, str] | None = None, use_skills: bool = True,
            steps: list[Step] | None = None, replay_only: bool = False) -> bool:
        params = params or {}
        self.log = RunLog(self.cfg.runs_dir, task, self.cfg.save_screenshots)
        hk = self.safety.start_hotkey()
        self.say(f"▶ {task}\n  safety: failsafe=top-left corner, kill hotkey={'ctrl+alt+cmd+k' if hk else 'n/a'}, Ctrl-C")
        t_start = time.monotonic()
        p = self.observe(fresh=True)
        task_norm = normalize_task(task, params)
        key = SkillStore.make_key(task_norm, p.info.get("bundle", ""))
        history: list[str] = []
        traj: list[tuple[Step, Anchor | None, Hit | None, Perception | None]] = []
        success = False
        replay_stats = (0, 0)
        try:
            sk = self.skills.find_for_task(task_norm, p.info.get("bundle", "")) if use_skills else None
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
            if not success and not replay_only:
                if steps is not None:
                    success = self._run_steps(steps, history, traj)
                else:
                    success = self._plan_loop(task, history, traj)
            fully_replayed = replay_stats[1] > 0 and replay_stats[0] == replay_stats[1]
            if success and traj and use_skills and not fully_replayed:
                self._save_skill(key, task, params, p.info.get("bundle", ""), traj)
        except Aborted as e:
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
            for k in ("label", "target", "text"):
                d[k] = fill(d.get(k), params)
            if isinstance(d.get("expect"), dict) and d["expect"].get("value"):
                d["expect"] = {**d["expect"], "value": fill(d["expect"]["value"], params)}
            steps.append((Step.from_dict(d), ss.anchor))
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

    def _plan_loop(self, task: str, history: list[str], traj: list) -> bool:
        for rnd in range(self.cfg.max_rounds):
            p = self.observe()
            t0 = time.monotonic()
            summary = ax.summarize(p.ax_nodes(), clip=p.frame.screen_rect) if ax.is_trusted() else ""
            plan = self.planner.plan(task, p.frame, p.info, summary, history)
            dt = (time.monotonic() - t0) * 1000
            self.say(f"🧠 L2 round {rnd + 1} ({dt:.0f} ms) [{plan.status}] {plan.thought}")
            if self.log:
                self.log.log({"event": "plan", "round": rnd + 1, "ms": dt, "status": plan.status,
                              "thought": plan.thought, "steps": [s.to_dict() for s in plan.steps]})
            if plan.status == "fail":
                return False
            if not plan.steps:
                if plan.status == "done":
                    return True
                history.append("(planner returned no steps)")
                continue
            all_ok = True
            for i, st in enumerate(plan.steps):
                has_next_target = i + 1 < len(plan.steps) and plan.steps[i + 1].needs_target
                need_next_round = i == len(plan.steps) - 1 and plan.status != "done"
                r = self.execute(st, prefetch_next=(has_next_target or need_next_round))
                history.append(f"{st.describe()} -> {'OK' if r.ok else 'FAILED: ' + r.msg}")
                if not r.ok:
                    all_ok = False
                    break
                traj.append((st, None, r.hit, r.before))
            if all_ok and plan.status == "done":
                return True
        return False

    def _save_skill(self, key: str, task: str, params: dict, bundle: str, traj: list) -> None:
        sk = Skill(key=key, task=normalize_task(task, params), bundle=bundle)
        for i, (st, anchor, hit, before) in enumerate(traj):
            d = st.to_dict()
            for k in ("label", "target", "text"):
                d[k] = templatize(d.get(k), params)
            if isinstance(d.get("expect"), dict) and d["expect"].get("value"):
                d["expect"] = {**d["expect"], "value": templatize(d["expect"]["value"], params)}
            if anchor is None and hit is not None and before is not None:
                anchor = self.skills.make_anchor(key, i, hit, before)
            sk.steps.append(SkillStep(d, anchor))
        self.skills.save(sk)
        self.say(f"💾 saved L0 skill {key} ({len(sk.steps)} steps) — next run of this task will replay without the LLM")
