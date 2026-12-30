"""Real pipes and synthetic backends. No browser, desktop input or screen access."""
import io
import json
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from fastcua import preview
from fastcua.agent import _LiveTakeoverGate
from fastcua.config import Config
from fastcua.geometry import Frame
from fastcua.realtime import auto_select_backend
from fastcua.safety import Safety
from fastcua.session import BackgroundSession


def until(check, timeout=3):
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "condition did not become true"
        time.sleep(0.01)


def frame():
    return Frame(np.zeros((48, 80, 3), dtype=np.uint8), 0, 0, 1)


@pytest.mark.parametrize("options", [
    {"app": "Test", "window_id": 0}, {"app": "Test", "window_id": True},
    {"window_id": 12}, {"window_id": 12, "app": "Test", "virtual_display": True},
    {"window_id": 12, "app": "Test", "backend": "desktop"},
    {"window_id": 12, "app": "Test", "backend": "cdp"},
    {"window_id": 12, "app": "Test", "vm_name": "guest"},
])
def test_reject_incompatible_pin(options):
    with pytest.raises(ValueError):
        auto_select_backend("", **options)


def test_pause_still_detects_target_loss_after_failed_resume(tmp_path):
    backend = SimpleNamespace(is_alive=lambda: True, close=Mock(),
                              capture=Mock(side_effect=RuntimeError("temporary")))
    session = BackgroundSession(backend="pid", backend_obj=backend, cfg=Config(home=tmp_path))
    assert session.takeover()
    with pytest.raises(RuntimeError):
        session.resume()
    assert session.paused and session.info_dict()["resume_error"] == "RuntimeError"
    backend.is_alive = lambda: False
    assert session.wait_for_resume_event(timeout_s=2) == "stopped"
    session._mirror_thread.join(1)
    backend.close.assert_called_once()


def test_live_pause_monitors_after_failed_resume():
    backend = SimpleNamespace(has_live_window=lambda: True)
    safety = Safety()
    gate = _LiveTakeoverGate(backend, Mock(side_effect=RuntimeError("temporary")), safety)
    assert gate.takeover()
    with pytest.raises(RuntimeError):
        gate.resume()
    backend.has_live_window = lambda: False
    assert safety._killed.wait(2)
    assert gate._ev.is_set()


def child(code):
    return subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE)


def test_child_crash_restarts_stream_in_paused_state(monkeypatch, tmp_path):
    monkeypatch.setattr(preview, "_RESTART_DELAYS", (0.03, 0.06))
    log = tmp_path / "events"
    stopped = threading.Event()
    children = []

    def spawn(_):
        script = "import sys; sys.exit(7)"
        if children:
            script = f"""
import sys, json
with open({str(log)!r}, 'w') as output:
    for line in sys.stdin:
        obj = json.loads(line)
        print(obj['cmd'], obj.get('paused', ''), file=output, flush=True)
        if obj['cmd'] == 'quit': break
"""
        proc = child(script)
        children.append(proc)
        return proc

    with preview.PreviewClient(proc_factory=spawn, on_stop=stopped.set) as hud:
        hud.set_paused(True)
        hud.start_stream(SimpleNamespace(capture=lambda: (frame(), {})),
                         backend="pid", fps=15, revision=lambda: 0)
        until(lambda: log.exists() and "frame" in log.read_text())
        assert "state True" in log.read_text()
        stats = hud.diagnostics()
        assert stats["alive"] and stats["last_exit"] == 7 and stats["restarts"] == 1
        assert stats["fps"] > 0 and stats["capture_ms"] is not None
    assert len(children) == 2 and children[-1].returncode == 0 and not stopped.is_set()


def test_restart_limit_and_manual_recovery(monkeypatch, tmp_path):
    monkeypatch.setattr(preview, "_RESTART_DELAYS", (0.01, 0.02))
    factory = Mock(side_effect=lambda _: child("raise SystemExit(4)"))
    with preview.PreviewClient(proc_factory=factory) as hud:
        session = BackgroundSession(backend="pid", backend_obj=object(), cfg=Config(home=tmp_path), preview=hud)
        until(lambda: hud.exhausted)
        info = session.info_dict()
        assert factory.call_count == 3 and not info["preview"] and info["alive"]
        assert info["preview_stats"]["state"] == "failed"
        replacement = Mock()
        monkeypatch.setattr(preview, "PreviewClient", lambda **kwargs: replacement)
        session.ensure_preview(True, owner_pid=0)
        assert session.preview is replacement
        session.close()


def test_stop_during_backoff_never_reopens(monkeypatch):
    monkeypatch.setattr(preview, "_RESTART_DELAYS", (0.4,))
    factory = Mock(side_effect=lambda _: child("raise SystemExit(1)"))
    with preview.PreviewClient(proc_factory=factory) as hud:
        until(lambda: hud.diagnostics()["last_exit"] == 1)
    hud._reader_thread.join(1)
    assert not hud._reader_thread.is_alive() and factory.call_count == 1


def test_user_stop_never_restarts():
    factory = Mock(side_effect=lambda _: child("print('STOP', flush=True)"))
    stopped = threading.Event()
    with preview.PreviewClient(proc_factory=factory, on_stop=stopped.set) as hud:
        assert stopped.wait(2)
        hud._reader_thread.join(1)
        assert not hud.alive and factory.call_count == 1


def test_static_pid_skips_encoding_and_detects_single_pixel(monkeypatch):
    proc = SimpleNamespace(stdin=io.BytesIO(), stdout=(), poll=lambda: None, wait=lambda **k: 0)
    image = frame()
    encode = Mock(side_effect=lambda quality: bytes([image.image[0, 0, 0]]))
    monkeypatch.setattr(image, "encode_jpeg", encode)
    target = SimpleNamespace(capture=Mock(return_value=(image, {})))
    with preview.PreviewClient(proc_factory=lambda _: proc) as hud:
        hud.start_stream(target, backend="pid", fps=30, revision=lambda: 0)
        until(lambda: target.capture.call_count >= 5)
        assert encode.call_count == 1 and hud.diagnostics()["fps"] == 1
        image.image[0, 0, 0] = 255
        until(lambda: encode.call_count == 2)
        target.capture.side_effect = RuntimeError("private message")
        until(lambda: hud.diagnostics()["last_error"] is not None)
        assert "private message" not in json.dumps(hud.diagnostics())


@pytest.mark.skipif(not os.getenv("FASTCUA_STRESS_SECONDS"), reason="opt-in lifecycle stress")
def test_long_running_takeovers_and_disconnects(tmp_path):
    deadline = time.monotonic() + max(1, int(os.environ["FASTCUA_STRESS_SECONDS"]))
    cfg = Config(home=tmp_path)
    cycles = 0
    while time.monotonic() < deadline:
        backend = SimpleNamespace(is_alive=lambda: True, close=Mock(), capture=Mock(return_value=(frame(), {})))
        with BackgroundSession(backend="pid", backend_obj=backend, cfg=cfg) as session:
            for _ in range(5):
                assert session.takeover()
                assert session.resume()
                assert session.consume_user_intervened()
            assert session.resume_seq == 5
            assert session.takeover()
            backend.capture.side_effect = RuntimeError("transient")
            with pytest.raises(RuntimeError):
                session.resume()
            backend.is_alive = lambda: False
            assert session.wait_for_resume_event(timeout_s=2) == "stopped"
            session._mirror_thread.join(1)
            assert not session._mirror_thread.is_alive()
        backend.close.assert_called_once()
        cycles += 1
    print(f"{cycles} sessions, {cycles * 5} successful handoffs, {cycles} disconnects")
