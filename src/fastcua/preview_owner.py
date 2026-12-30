"""Identify the interactive caller before the CLI hands work to the daemon."""
from __future__ import annotations

from contextlib import closing
import os
import select
import subprocess
import sys
import threading


def _ancestor(rows: str, parent: int) -> int:
    processes = {}
    for row in rows.splitlines():
        parts = row.split(None, 3)
        if len(parts) == 4 and parts[0].isdigit() and parts[1].isdigit():
            processes[int(parts[0])] = (int(parts[1]), parts[2], os.path.basename(parts[3]))
    # Walk only our own ancestry. A shell used to run a single command may be
    # short-lived, so prefer agy even if it is several levels further up.
    shell = 0
    while parent > 1 and parent in processes:
        pid = parent
        parent, tty, name = processes.pop(pid)
        name = name.lstrip("-").lower()
        if name in {"agy", "agy-cli"}:
            return pid
        if tty not in {"?", "??", "-"} and name in {"bash", "zsh", "sh", "fish", "tcsh"}:
            shell = pid
    return shell


def caller_pid() -> int:
    if sys.platform != "darwin" or os.getppid() <= 1:
        return 0
    try:
        # comm excludes command arguments (prompts, tokens and shell scripts).
        rows = subprocess.check_output(
            ["/bin/ps", "-axo", "pid=,ppid=,tty=,comm="], text=True,
            errors="replace", timeout=1, stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return 0
    return _ancestor(rows, os.getppid())


def wait_for_exit(pid: int, cancel: threading.Event) -> bool:
    """Watch the actual process, including exit before it has been reaped."""
    if hasattr(select, "kqueue"):
        try:
            with closing(select.kqueue()) as queue:
                event = select.kevent(pid, filter=select.KQ_FILTER_PROC,
                                      flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                                      fflags=select.KQ_NOTE_EXIT)
                queue.control([event], 0, 0)
                while not cancel.is_set():
                    if queue.control(None, 1, 0.5):
                        return True
                return False
        except ProcessLookupError:
            return True
        except OSError:
            pass
    while not cancel.is_set():
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        cancel.wait(0.5)
    return False
