"""HUD dispatch and focus. Set FASTCUA_TEST_HUD=1 in a macOS GUI login for live checks."""
import io
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from fastcua import preview


def test_hud_dispatches_events_and_honors_quit_during_wait():
    import AppKit
    import Foundation

    # Only expose the non-activating operations. A selector may request
    # shutdown inside nextEvent, even if a click was also queued.
    closing = threading.Event()
    dispatched = []
    updates = []
    events = iter([None, "click", "late click"])

    def next_event(mask, deadline, mode, dequeue):
        assert mask == AppKit.NSEventMaskAny and dequeue
        assert mode == Foundation.NSDefaultRunLoopMode
        assert deadline.timeIntervalSinceNow() <= 0.1
        event = next(events)
        if event == "late click":
            closing.set()
        return event

    app = SimpleNamespace(
        nextEventMatchingMask_untilDate_inMode_dequeue_=next_event,
        sendEvent_=dispatched.append,
        updateWindows=lambda: updates.append(True),
    )
    preview._run_hud_events(app, closing.is_set)
    assert dispatched == ["click"]
    assert len(updates) == 2


@pytest.mark.skipif(sys.platform != "darwin" or os.getenv("FASTCUA_TEST_HUD") != "1",
                    reason="requires an interactive macOS login and FASTCUA_TEST_HUD=1")
@pytest.mark.parametrize("shutdown", ["quit", "eof", "owner", "restart"])
def test_live_hud_paints_without_activation(shutdown):
    """Only synthetic JPEGs and window metadata. No screen capture or desktop input."""
    import AppKit
    import Foundation
    import Quartz
    from PIL import Image

    workspace = AppKit.NSWorkspace.sharedWorkspace()
    center = workspace.notificationCenter()
    activated = set()
    stopped = threading.Event()

    def activated_app(note):
        activated.add(note.userInfo()[AppKit.NSWorkspaceApplicationKey].processIdentifier())

    def tick():
        Foundation.NSRunLoop.currentRunLoop().runUntilDate_(
            Foundation.NSDate.dateWithTimeIntervalSinceNow_(0.02))
        assert workspace.frontmostApplication().processIdentifier() == original

    def painted(size):
        windows = Quartz.CGWindowListCopyWindowInfo(
            Quartz.kCGWindowListOptionOnScreenOnly, Quartz.kCGNullWindowID)
        for window in windows or ():
            if window["kCGWindowOwnerPID"] == proc.pid:
                bounds = window["kCGWindowBounds"]
                if (bounds["Width"], bounds["Height"]) == size:
                    return True
        return False

    hud = preview.PreviewClient(on_stop=stopped.set)
    original = workspace.frontmostApplication().processIdentifier()
    observer = center.addObserverForName_object_queue_usingBlock_(
        AppKit.NSWorkspaceDidActivateApplicationNotification, None, None, activated_app)
    try:
        with hud:
            proc = hud._proc
            assert proc is not None
            # A live process alone is insufficient. Require two actual resizes
            # away from the initial 340x220 panel, including while paused.
            for paused, size, expected in [(False, (200, 100), (340, 170)), (True, (100, 200), (110, 220))]:
                data = io.BytesIO()
                Image.new("RGB", size, "teal").save(data, "JPEG")
                assert hud.set_paused(paused)
                assert hud.update(data.getvalue())
                deadline = time.monotonic() + 5
                while not painted(expected):
                    assert proc.poll() is None and time.monotonic() < deadline, expected
                    tick()
                tick()
            if shutdown == "restart":
                first = proc
                first.terminate()
                deadline = time.monotonic() + 5
                while hud._proc is first or not hud.alive:
                    assert time.monotonic() < deadline
                    tick()
                proc = hud._proc
                assert first.pid not in activated and hud.diagnostics()["restarts"] == 1
                assert hud.update(data.getvalue())
                while not painted(expected):
                    assert proc.poll() is None and time.monotonic() < deadline
                    tick()
            assert hud.set_paused(False)
            if shutdown == "owner":
                with subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"],
                                      stdin=subprocess.PIPE) as owner:
                    hud.watch_owner(owner.pid)
                    owner.stdin.close()
                    owner.wait(timeout=2)
            elif shutdown == "eof":
                proc.stdin.close()
            else:
                hud.close()
            assert proc.wait(timeout=3) == 0
            hud._reader_thread.join(timeout=1)
            tick()
            assert proc.pid not in activated
            assert not stopped.is_set()
    finally:
        center.removeObserver_(observer)
