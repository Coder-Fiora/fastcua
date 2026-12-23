"""Auto-compiled native macOS ObjC/C accelerator (ScreenCaptureKit + fast AX BFS).

Compiles `native/fastcua_native.m` once into `~/.fastcua/cache/libfastcua_native.dylib`
(recompiled automatically when source mtime changes). Silently returns None if disabled
via `FASTCUA_NO_NATIVE=1`, non-macOS, or if clang is unavailable.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
from pathlib import Path

_lock = threading.Lock()
_lib: ctypes.CDLL | None = None
_tried = False


class FcAxNodeRec(ctypes.Structure):
    _fields_ = [
        ("idx", ctypes.c_int32),
        ("depth", ctypes.c_int32),
        ("enabled", ctypes.c_int32),
        ("has_rect", ctypes.c_int32),
        ("x", ctypes.c_double),
        ("y", ctypes.c_double),
        ("w", ctypes.c_double),
        ("h", ctypes.c_double),
        ("role_off", ctypes.c_uint32),
        ("role_len", ctypes.c_uint32),
        ("title_off", ctypes.c_uint32),
        ("title_len", ctypes.c_uint32),
        ("desc_off", ctypes.c_uint32),
        ("desc_len", ctypes.c_uint32),
        ("value_off", ctypes.c_uint32),
        ("value_len", ctypes.c_uint32),
        ("ident_off", ctypes.c_uint32),
        ("ident_len", ctypes.c_uint32),
        ("ph_off", ctypes.c_uint32),
        ("ph_len", ctypes.c_uint32),
    ]


class FcAxSnapshotResult(ctypes.Structure):
    _fields_ = [
        ("gen", ctypes.c_uint32),
        ("count", ctypes.c_int32),
        ("nodes", ctypes.POINTER(FcAxNodeRec)),
        ("strings", ctypes.c_void_p),
        ("strings_len", ctypes.c_size_t),
    ]


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_ip = ctypes.POINTER(ctypes.c_int)
    c_u64p = ctypes.POINTER(ctypes.c_uint64)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)

    lib.fc_sck_start.argtypes = [ctypes.c_int]
    lib.fc_sck_start.restype = ctypes.c_int

    lib.fc_sck_stop.argtypes = []
    lib.fc_sck_stop.restype = None

    lib.fc_sck_status.argtypes = [c_u64p, c_dp]
    lib.fc_sck_status.restype = ctypes.c_int

    lib.fc_sck_grab_rgb.argtypes = [
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_u8p, ctypes.c_size_t,
        c_ip, c_ip, c_dp, c_dp, c_dp, c_dp, c_u64p,
    ]
    lib.fc_sck_grab_rgb.restype = ctypes.c_int

    lib.fc_sck_grab_thumb.argtypes = [
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, c_u8p, ctypes.c_size_t, c_ip, c_ip, c_u64p,
    ]
    lib.fc_sck_grab_thumb.restype = ctypes.c_int

    lib.fc_ax_snapshot.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ]
    lib.fc_ax_snapshot.restype = ctypes.POINTER(FcAxSnapshotResult)

    lib.fc_ax_snapshot_free.argtypes = [ctypes.POINTER(FcAxSnapshotResult)]
    lib.fc_ax_snapshot_free.restype = None

    lib.fc_ax_perform_action.argtypes = [ctypes.c_uint32, ctypes.c_int32, ctypes.c_char_p]
    lib.fc_ax_perform_action.restype = ctypes.c_int

    lib.fc_ax_set_value.argtypes = [ctypes.c_uint32, ctypes.c_int32, ctypes.c_char_p]
    lib.fc_ax_set_value.restype = ctypes.c_int

    lib.fc_ax_focus.argtypes = [ctypes.c_uint32, ctypes.c_int32]
    lib.fc_ax_focus.restype = ctypes.c_int

    lib.fc_ax_copy_actions.argtypes = [ctypes.c_uint32, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int]
    lib.fc_ax_copy_actions.restype = ctypes.c_int

    lib.fc_ax_get_value_str.argtypes = [ctypes.c_uint32, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int]
    lib.fc_ax_get_value_str.restype = ctypes.c_int

    lib.fc_ax_focused_rect.argtypes = [c_dp, c_dp, c_dp, c_dp, ctypes.c_char_p, ctypes.c_int]
    lib.fc_ax_focused_rect.restype = ctypes.c_int


def load_native() -> ctypes.CDLL | None:
    global _lib, _tried
    if sys.platform != "darwin" or os.environ.get("FASTCUA_NO_NATIVE") == "1":
        return None
    if _tried:
        return _lib
    with _lock:
        if _tried:
            return _lib
        _tried = True
        src = Path(__file__).resolve().parent / "native" / "fastcua_native.m"
        if not src.exists():
            return None
        home = Path(os.environ.get("FASTCUA_HOME_DIR", str(Path.home() / ".fastcua")))
        cache_dir = home / "cache"
        dylib = cache_dir / "libfastcua_native.dylib"
        need_build = (not dylib.exists()) or (dylib.stat().st_mtime < src.stat().st_mtime)
        if need_build:
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                tmp_out = cache_dir / f"libfastcua_native.{os.getpid()}.dylib"
                cmd = [
                    "clang", "-O3", "-shared", "-fobjc-arc", "-fPIC",
                    "-Wno-deprecated-declarations",
                    str(src), "-o", str(tmp_out),
                    "-framework", "Foundation",
                    "-framework", "ApplicationServices",
                    "-framework", "CoreGraphics",
                    "-framework", "CoreMedia",
                    "-framework", "CoreVideo",
                    "-framework", "ScreenCaptureKit",
                ]
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                if res.returncode != 0:
                    tmp_out.unlink(missing_ok=True)
                    return None
                os.replace(tmp_out, dylib)
            except Exception:
                return None
        try:
            lib = ctypes.CDLL(str(dylib))
            _configure_signatures(lib)
            _lib = lib
        except Exception:
            _lib = None
        return _lib
