"""Zero-dependency persistent stdio MCP server for fastcua.

Turns fastcua into a model-agnostic Computer Use backend that ANY MCP-compatible
model or host (Claude, Gemini CLI, Cursor, OpenCode, Ollama/vLLM agents...) can
drive directly — returning native MCP `image` + `text` blocks so models see the
screen without extra file-reading glue.

Run with: `fastcua mcp` (supports both newline-delimited JSON and Content-Length framing).
"""
from __future__ import annotations

import base64
import contextlib
from dataclasses import dataclass
import io
import json
import queue
import re
import sys
import threading
from pathlib import Path
from typing import Any

from . import __version__
from .agent import Agent
from .capture import stop_sck
from .config import Config

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "fastcua", "version": __version__}

_SHOT_LINE_RE = re.compile(r"\|\s*screenshot:\s*(.+)$", re.M)

_SESSION_PROPS: dict[str, Any] = {
    "backend": {"type": "string", "enum": ["auto", "desktop", "cdp", "pid", "vm"]},
    "task": {"type": "string", "description": "Task intent for auto backend selection"},
    "url": {"type": "string", "description": "Initial or target URL for cdp backend"},
    "app": {"type": "string", "description": "Target macOS application name for pid backend"},
    "window_id": {"type": "integer", "minimum": 1, "maximum": 4294967295,
                  "description": "Pin an existing --app window listed by fastcua_session action=windows"},
    "headless": {"type": "boolean", "description": "Run cdp browser headless (omit: hidden headed window for takeover; true: headless Chromium; false: visible window)"},
    "preview": {"type": "boolean", "description": "Show top-right floating PiP preview HUD (default true)"},
    "cdp_port": {"type": "integer", "description": "Attach to or launch cdp on this local port"},
    "virtual_display": {"type": "boolean", "description": "Move pid app onto headless CGVirtualDisplay"},
    "vm_url": {"type": "string", "description": "Guest vm-agent HTTP endpoint"},
    "vm_name": {"type": "string", "description": "Local lume/tart VM name"},
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "fastcua_session",
        "description": (
            "Start, inspect, take over, resume, wait for 1-click resume, or stop a persistent non-intrusive background session "
            "(isolated CDP browser, background macOS app via pid, or VM) with the top-right floating PiP preview HUD."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": {"type": "string", "enum": ["start", "windows", "status", "stop", "takeover", "resume", "wait-resume"]},
                **_SESSION_PROPS,
                "reset": {"type": "boolean", "default": False, "description": "Reset session task state and reload the bound page (reuses compatible browser profile unless backend/options changed)"},
                "observe": {"type": "boolean", "default": True, "description": "Return observation on wait-resume"},
                "shot": {"type": "boolean", "description": "Force saving (true) or skipping (false) screenshot on wait-resume"},
                "ocr_mode": {"type": "string", "enum": ["auto", "always", "fast", "never"], "default": "auto"},
                "timeout": {"type": "number", "description": "Optional timeout seconds for wait-resume"},
            },
        },
    },
    {
        "name": "fastcua_observe",
        "description": (
            "Observe the active macOS window or active background session (app, title, url, AX/DOM-AX tree, "
            "numbered SoM controls, optional OCR, and inline screenshot). "
            "Pass diff=true on follow-up turns to get only +/- line changes and save context tokens. "
            "Pass som=true for unlabeled icon boxes or som_all=true to number ALL interactive controls."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "ocr_mode": {"type": "string", "enum": ["auto", "always", "fast", "never"], "default": "auto"},
                "som": {"type": "boolean", "default": False, "description": "Draw numbered SoM overlay on unlabeled controls"},
                "som_all": {"type": "boolean", "default": False, "description": "Draw numbered SoM overlay on ALL interactive controls"},
                "roi": {"type": "string", "description": "Crop preset (top-right, toolbar, sidebar...) or x1,y1,x2,y2"},
                "diff": {"type": "boolean", "default": False, "description": "Return only +/- changes vs previous observe"},
                "shot": {"type": "boolean", "description": "Force saving (true) or skipping (false) screenshot"},
                "include_image": {"type": "boolean", "description": "Embed screenshot as an MCP image block (default true when captured)"},
                "full": {"type": "boolean", "default": False, "description": "Capture whole virtual screen"},
                "out": {"type": "string", "description": "Optional screenshot output path"},
                **_SESSION_PROPS,
            },
        },
    },
    {
        "name": "fastcua_act",
        "description": (
            "Execute 1 to 6 semantic GUI, browser (`goto`), or script steps (supports `applescript`, optional `shell`, and L1 grounding) "
            "and optionally return post-action observation + screenshot. Reuses active background session and recent Perception. "
            "Prefer `goto`/`label`/`som` in background sessions, or `applescript` for scriptable desktop apps."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["steps"],
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "List of step dicts (action, label, target, role, near, index, som, roi, rel, xy, text, url, keys, expect...)",
                },
                "observe": {"type": "boolean", "default": True, "description": "Return trailing observation"},
                "ocr_mode": {"type": "string", "enum": ["auto", "always", "fast", "never"], "default": "auto"},
                "diff": {"type": "boolean", "default": False},
                "som": {"type": "boolean", "default": False},
                "som_all": {"type": "boolean", "default": False},
                "shot": {"type": "boolean"},
                "include_image": {"type": "boolean", "description": "Embed screenshot as an MCP image block when captured"},
                "allow_shell": {"type": "boolean", "default": False, "description": "Allow 'shell' steps in this batch"},
                "skill": {"type": "string", "description": "Save successful trajectory as L0 skill under this task name"},
                "params": {"type": "object", "additionalProperties": {"type": "string"}},
                "yes_dangerous": {"type": "boolean", "default": False},
                "close_session": {"type": "boolean", "default": False, "description": "Close the background session after completing steps"},
                **_SESSION_PROPS,
            },
        },
    },
    {
        "name": "fastcua_replay",
        "description": "Replay a cached L0 skill by task name (fast, zero LLM). Returns L0_MISS if not cached.",
        "inputSchema": {
            "type": "object",
            "required": ["task"],
            "properties": {
                "task": {"type": "string"},
                "params": {"type": "object", "additionalProperties": {"type": "string"}},
                "observe": {"type": "boolean", "default": True},
                "diff": {"type": "boolean", "default": False},
                "shot": {"type": "boolean"},
                "include_image": {"type": "boolean"},
                "yes_dangerous": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "fastcua_locate",
        "description": "Debug L1 grounding for a single element (AX/OCR/SoM/VLM) and optionally move/click.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "label": {"type": "string"},
                "target": {"type": "string"},
                "role": {"type": "string"},
                "near": {"type": "string"},
                "index": {"type": "integer"},
                "som": {"type": "integer"},
                "roi": {"type": "string"},
                "ocr_mode": {"type": "string", "enum": ["auto", "always", "fast", "never"], "default": "auto"},
                "move": {"type": "boolean", "default": False},
                "click": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "fastcua_skills",
        "description": "List, remove, or clear cached L0 skills.",
        "inputSchema": {
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": {"type": "string", "enum": ["list", "clear", "rm"]},
                "key": {"type": "string"},
            },
        },
    },
    {
        "name": "fastcua_probe",
        "description": (
            "Inspect whether a task can be auto-routed to a macOS script (0 screenshot / 0 LLM) "
            "and probe the frontmost (or named) macOS app's AppleScript/JXA/CDP scripting capabilities."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Optional natural-language task to check for deterministic script routing"},
                "app": {"type": "string", "description": "Optional macOS app name to probe instead of frontmost app"},
            },
        },
    },
    {
        "name": "fastcua_cdp",
        "description": (
            "Directly inspect or control a local Chromium browser (Chrome/Edge/Arc/Brave with --remote-debugging-port=9222) "
            "via CDP: list tabs, extract DOM/text, click by selector or text, type into inputs, navigate, or evaluate JS."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "op": {"type": "string", "enum": ["tabs", "dom", "text", "click", "type", "navigate", "eval"], "default": "dom"},
                "selector": {"type": "string"},
                "text": {"type": "string"},
                "value": {"type": "string"},
                "url": {"type": "string"},
                "expr": {"type": "string"},
                "port": {"type": "integer"},
                "tab": {"type": "integer", "default": 0},
            },
        },
    },
    {
        "name": "fastcua_run",
        "description": (
            "Run a natural-language task end-to-end using fastcua's L0 replay -> L0-script auto-router -> L1/L2 loop "
            "(requires FASTCUA_PLANNER_MODEL unless matched by L0 skill or macOS auto-script)."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["task"],
            "properties": {
                "task": {"type": "string"},
                "params": {"type": "object", "additionalProperties": {"type": "string"}},
                "no_skills": {"type": "boolean", "default": False},
                "no_auto_script": {"type": "boolean", "default": False},
                "allow_shell": {"type": "boolean", "default": False},
                "yes_dangerous": {"type": "boolean", "default": False},
            },
        },
    },
]


def _ocr_flags(mode: str | None) -> list[str]:
    m = (mode or "auto").lower()
    if m == "always":
        return ["--ocr"]
    if m == "fast":
        return ["--ocr-fast"]
    if m == "never":
        return ["--no-ocr"]
    return []


def _shot_flags(shot: bool | None) -> list[str]:
    if shot is True:
        return ["--shot"]
    if shot is False:
        return ["--no-shot"]
    return []


def _extract_inline_image(out_text: str, include_image: bool) -> bytes | None:
    if not include_image or not out_text:
        return None
    m = _SHOT_LINE_RE.search(out_text)
    if not m:
        return None
    raw_path = m.group(1).strip()
    if not raw_path or raw_path.startswith("skipped"):
        return None
    p = Path(raw_path)
    try:
        if p.is_file():
            return p.read_bytes()
    except OSError:
        return None
    return None


def _session_flags(args: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    if args.get("backend"):
        flags.extend(["--backend", str(args["backend"])])
    if args.get("task"):
        flags.extend(["--task", str(args["task"])])
    if args.get("url") is not None:
        flags.extend(["--url", str(args["url"])])
    if args.get("app") is not None:
        flags.extend(["--app", str(args["app"])])
    if args.get("window_id") is not None:
        if type(args["window_id"]) is not int:
            raise ValueError("window_id must be an integer")
        flags.extend(["--window-id", str(args["window_id"])])
    if args.get("headless") is True:
        flags.append("--headless")
    elif args.get("headless") is False:
        flags.append("--no-headless")
    if args.get("preview") is True:
        flags.append("--preview")
    elif args.get("preview") is False:
        flags.append("--no-preview")
    if args.get("cdp_port") is not None:
        flags.extend(["--cdp-port", str(int(args["cdp_port"]))])
    if args.get("virtual_display"):
        flags.append("--virtual-display")
    if args.get("vm_url") is not None:
        flags.extend(["--vm-url", str(args["vm_url"])])
    if args.get("vm_name") is not None:
        flags.extend(["--vm-name", str(args["vm_name"])])
    return flags


def _call_tool(name: str, args: dict[str, Any], agent: Agent, cfg: Config) -> tuple[str, bool, bytes | None]:
    from . import cli

    if (
        name in ("fastcua_act", "fastcua_observe", "fastcua_locate", "fastcua_run", "fastcua_replay")
        and str(args.get("backend") or "").strip().lower() != "desktop"
        and agent.bg_session is not None
        and agent.bg_session.is_alive()
        and agent.bg_session.paused
    ):
        return (
            "session is paused for user takeover; call fastcua_session with action='resume', 'wait-resume', or 'stop' before continuing",
            True,
            None,
        )

    argv: list[str]
    want_img = bool(cfg.mcp_inline_image if args.get("include_image") is None else args.get("include_image"))
    if name == "fastcua_session":
        act = str(args.get("action") or "status")
        argv = ["session", act, *_session_flags(args)]
        if args.get("reset"):
            argv.append("--reset")
        if act == "wait-resume":
            argv.extend([*_ocr_flags(args.get("ocr_mode")), *_shot_flags(args.get("shot"))])
            if args.get("observe") is False:
                argv.append("--no-observe")
            if args.get("timeout") is not None:
                argv.extend(["--timeout", str(float(args["timeout"]))])
            want_img = bool(cfg.mcp_inline_image if args.get("include_image") is None else args.get("include_image"))
        else:
            want_img = False
    elif name == "fastcua_observe":
        argv = ["observe", *_ocr_flags(args.get("ocr_mode")), *_shot_flags(args.get("shot")), *_session_flags(args)]
        if args.get("som"):
            argv.append("--som")
        if args.get("som_all"):
            argv.append("--som-all")
        if args.get("diff"):
            argv.append("--diff")
        if args.get("full"):
            argv.append("--full")
        if args.get("roi"):
            argv.extend(["--roi", str(args["roi"])])
        if args.get("out"):
            argv.extend(["--out", str(args["out"])])
        agent.perc = None
    elif name == "fastcua_act":
        steps = args.get("steps")
        if not isinstance(steps, list):
            return "invalid input: 'steps' must be a JSON array", True, None
        argv = ["act", json.dumps(steps, ensure_ascii=False),
                *_ocr_flags(args.get("ocr_mode")), *_shot_flags(args.get("shot")), *_session_flags(args)]
        if args.get("observe") is False:
            argv.append("--no-observe")
        if args.get("diff"):
            argv.append("--diff")
        if args.get("som"):
            argv.append("--som")
        if args.get("som_all"):
            argv.append("--som-all")
        if args.get("allow_shell"):
            argv.append("--allow-shell")
        if args.get("close_session"):
            argv.append("--close-session")
        if args.get("skill"):
            argv.extend(["--skill", str(args["skill"])])
        for k, v in (args.get("params") or {}).items():
            argv.extend(["-p", f"{k}={v}"])
        if args.get("yes_dangerous"):
            argv.append("--yes-dangerous")
        agent.try_reuse_perc(cfg.daemon_perc_ttl_s)
    elif name == "fastcua_replay":
        task = args.get("task")
        if not task:
            return "invalid input: 'task' is required", True, None
        argv = ["replay", str(task), *_shot_flags(args.get("shot"))]
        for k, v in (args.get("params") or {}).items():
            argv.extend(["-p", f"{k}={v}"])
        if args.get("observe") is False:
            argv.append("--no-observe")
        if args.get("diff"):
            argv.append("--diff")
        if args.get("yes_dangerous"):
            argv.append("--yes-dangerous")
        agent.perc = None
    elif name == "fastcua_locate":
        argv = ["locate"]
        if args.get("label"):
            argv.append(str(args["label"]))
        if args.get("target"):
            argv.extend(["--target", str(args["target"])])
        if args.get("role"):
            argv.extend(["--role", str(args["role"])])
        if args.get("near"):
            argv.extend(["--near", str(args["near"])])
        if args.get("index") is not None:
            argv.extend(["--index", str(int(args["index"]))])
        if args.get("som") is not None:
            argv.extend(["--som", str(int(args["som"]))])
        if args.get("roi"):
            argv.extend(["--roi", str(args["roi"])])
        argv.extend(_ocr_flags(args.get("ocr_mode")))
        if args.get("move"):
            argv.append("--move")
        if args.get("click"):
            argv.append("--click")
        agent.try_reuse_perc(cfg.daemon_perc_ttl_s)
        want_img = False
    elif name == "fastcua_skills":
        act = str(args.get("action") or "list")
        argv = ["skills", act]
        if args.get("key"):
            argv.append(str(args["key"]))
        want_img = False
    elif name == "fastcua_probe":
        argv = ["probe"]
        if args.get("task"):
            argv.append(str(args["task"]))
        if args.get("app"):
            argv.extend(["--app", str(args["app"])])
        want_img = False
    elif name == "fastcua_cdp":
        argv = ["cdp", str(args.get("op", "dom"))]
        for k, flag in (("selector", "--selector"), ("text", "--text"), ("value", "--value"), ("url", "--url"), ("expr", "--expr")):
            if args.get(k):
                argv.extend([flag, str(args[k])])
        if args.get("port") is not None:
            argv.extend(["--port", str(int(args["port"]))])
        if args.get("tab") is not None:
            argv.extend(["--tab", str(int(args["tab"]))])
        want_img = False
    elif name == "fastcua_run":
        task = args.get("task")
        if not task:
            return "invalid input: 'task' is required", True, None
        argv = ["run", str(task)]
        for k, v in (args.get("params") or {}).items():
            argv.extend(["-p", f"{k}={v}"])
        if args.get("no_skills"):
            argv.append("--no-skills")
        if args.get("no_auto_script"):
            argv.append("--no-auto-script")
        if args.get("allow_shell"):
            argv.append("--allow-shell")
        if args.get("yes_dangerous"):
            argv.append("--yes-dangerous")
        want_img = False
    else:
        return f"unknown tool: {name}", True, None

    buf = io.StringIO()
    agent.log = None
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            rc = cli.dispatch(argv, cfg, agent=agent)
    except SystemExit as e:
        rc = int(e.code) if isinstance(e.code, int) else 1
    except Exception as e:
        buf.write(f"error: {e}\n")
        rc = 1
    out = buf.getvalue().strip() or ("OK" if rc == 0 else f"exit {rc}")
    img_bytes = _extract_inline_image(out, want_img)
    is_err = rc not in (0, 3) if name == "fastcua_act" else (rc != 0)
    return out, is_err, img_bytes


def handle_request(req: dict[str, Any], agent: Agent, cfg: Config | None = None) -> dict[str, Any] | None:
    """Handle one JSON-RPC 2.0 MCP message. Returns response dict or None for notifications."""
    cfg = cfg or Config()
    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params") or {}

    if method == "notifications/initialized" or (req_id is None and str(method or "").startswith("notifications/")):
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": params.get("protocolVersion") or PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        tname = str(params.get("name") or "")
        targs = params.get("arguments") or {}
        if not isinstance(targs, dict):
            targs = {}
        text, is_err, img_bytes = _call_tool(tname, targs, agent, cfg)
        content: list[dict[str, Any]] = [{"type": "text", "text": text}]
        if img_bytes:
            content.append({
                "type": "image",
                "data": base64.b64encode(img_bytes).decode("ascii"),
                "mimeType": "image/jpeg",
            })
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": content,
                "isError": is_err,
            },
        }
    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _read_message(stream) -> tuple[dict[str, Any] | None, str]:
    """Read one MCP JSON-RPC message; auto-detects Content-Length framing vs NDJSON."""
    while True:
        line = stream.readline()
        if not line:
            return None, "ndjson"
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(b"{"):
            return json.loads(stripped.decode("utf-8")), "ndjson"
        # Content-Length header framing
        headers: dict[str, str] = {}
        cur = line
        while cur and cur.strip():
            if b":" in cur:
                k, v = cur.decode("utf-8", "ignore").split(":", 1)
                headers[k.strip().lower()] = v.strip()
            cur = stream.readline()
        length = int(headers.get("content-length", "0"))
        if length <= 0:
            return None, "lsp"
        body = stream.read(length)
        if not body:
            return None, "lsp"
        return json.loads(body.decode("utf-8")), "lsp"


def _write_message(stream, msg: dict[str, Any], mode: str) -> None:
    data = json.dumps(msg, ensure_ascii=False).encode("utf-8")
    if mode == "lsp":
        header = f"Content-Length: {len(data)}\r\n\r\n".encode("ascii")
        stream.write(header + data)
    else:
        stream.write(data + b"\n")
    stream.flush()


def _handle_control_session_call(
    targs: dict[str, Any],
    agent: Agent,
    exec_lock: threading.Lock,
    *, bound=None,
) -> tuple[str, bool]:
    act = str(targs.get("action") or "status")
    sess = agent.bg_session
    if bound is not None:
        original, rev = bound
        if original is None or sess is not original or sess.takeover_rev != rev:
            return "■ session changed before control request", True
    if act == "status":
        info = agent.session_status()
        return json.dumps(info, ensure_ascii=False, indent=2), False
    if act == "takeover":
        if not agent.in_background or sess is None:
            return "■ no active background session to take over", True
        sess.takeover()
        return json.dumps(sess.info_dict(), ensure_ascii=False, indent=2), False
    if act == "resume":
        if not agent.in_background or sess is None:
            return "■ no active background session to resume", True
        if not sess.resume():
            return "■ resume cancelled or no longer paused", True
        return json.dumps(sess.info_dict(), ensure_ascii=False, indent=2), False
    if act == "stop":
        closed = agent.request_session_stop()
        if exec_lock.acquire(blocking=False):
            try:
                agent.finish_session_stop()
            finally:
                exec_lock.release()
        return ("session stopped" if closed else "no active background session"), False
    return f"unsupported control action: {act}", True


def _tool_response(req_id: Any, text: str, is_err: bool, img_bytes: bytes | None = None) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    if img_bytes:
        content.append({
            "type": "image",
            "data": base64.b64encode(img_bytes).decode("ascii"),
            "mimeType": "image/jpeg",
        })
    return {"jsonrpc": "2.0", "id": req_id, "result": {"content": content, "isError": is_err}}


@dataclass
class _SessionStart:
    # Followers can be enqueued before the session exists. The single consumer
    # resolves this binding before executing any of them.
    session_id: str | None = None
    rev: int = 0
    complete: bool = False


@dataclass
class _QueuedJob:
    req: dict[str, Any]
    mode: str
    req_id: Any
    tname: str
    cancel_gen: int
    stop_epoch: int
    read_only: bool
    bound_session_id: str | None
    bound_rev: int
    starts: _SessionStart | None = None
    depends_on: _SessionStart | None = None


def serve(*, in_s=None, out_s=None, agent: Agent | None = None, max_queue_size: int = 64) -> int:
    cfg = Config()
    ag = agent if agent is not None else Agent(cfg, verbose=True, warmup=True)
    exec_lock = threading.Lock()
    write_lock = threading.Lock()
    ctl_lock = threading.Lock()
    ag._exec_lock = exec_lock
    in_stream = in_s if in_s is not None else sys.stdin.buffer
    out_stream = out_s if out_s is not None else sys.stdout.buffer
    job_queue: queue.Queue[_QueuedJob | None] = queue.Queue(maxsize=max(1, int(max_queue_size)))
    control_threads: set[threading.Thread] = set()
    cancel_gen = [0]
    closing = threading.Event()
    pending_start = None

    def _send(msg: dict[str, Any], mode: str) -> None:
        with write_lock:
            try:
                _write_message(out_stream, msg, mode)
            except (BrokenPipeError, OSError):
                pass

    def _spawn_control_thread(target, args: tuple, *, name: str) -> None:
        def _runner() -> None:
            try:
                target(*args)
            finally:
                with ctl_lock:
                    control_threads.discard(threading.current_thread())

        t = threading.Thread(target=_runner, daemon=True, name=name)
        with ctl_lock:
            control_threads.add(t)
        t.start()

    def _drain_cancelled_jobs(reason: str) -> None:
        while True:
            try:
                pending = job_queue.get_nowait()
            except queue.Empty:
                break
            if pending is None:
                job_queue.put(None)
                break
            _send(_tool_response(pending.req_id, reason, True), pending.mode)
            job_queue.task_done()

    def _run_wait_resume(req_id: Any, targs: dict[str, Any], mode: str, sess) -> None:
        from . import cli
        if not ag.in_background or sess is None:
            _send(_tool_response(req_id, "■ no active background session", True), mode)
            return
        try:
            timeout_v = float(targs["timeout"]) if targs.get("timeout") is not None else None
        except (TypeError, ValueError):
            _send(_tool_response(req_id, "invalid timeout", True), mode)
            return
        outcome = sess.wait_for_resume_event(timeout_s=timeout_v)
        if outcome == "stopped":
            _send(_tool_response(req_id, "[SESSION_STOPPED] Background session stopped.", False), mode)
            return
        if outcome == "replaced":
            _send(_tool_response(req_id, "[WAIT_REPLACED] Replaced by a newer wait-resume listener.", False), mode)
            return
        if outcome == "timeout":
            _send(_tool_response(req_id, "[WAIT_TIMEOUT] Timed out waiting for user resume.", True), mode)
            return
        buf_w = io.StringIO()
        is_err = False
        stopped_now = False
        want_img = bool(Config().mcp_inline_image if targs.get("include_image") is None else targs.get("include_image"))
        with exec_lock:
            if ag.bg_session is not sess or not sess.is_alive() or sess.stopped_by_user:
                stopped_now = True
            else:
                try:
                    cfg_w = Config()
                    ag.configure(cfg_w)
                    sess.consume_user_intervened()
                    ag.perc = None
                    if targs.get("observe") is not False:
                        shot_v = targs.get("shot") if isinstance(targs.get("shot"), bool) else None
                        with contextlib.redirect_stdout(buf_w), contextlib.redirect_stderr(buf_w):
                            cli._print_observation(
                                cfg_w,
                                p=None,
                                ocr_mode=str(targs.get("ocr_mode") or "auto"),
                                som=bool(targs.get("som", False)),
                                som_all=bool(targs.get("som_all", False)),
                                shot=shot_v,
                                from_act=False,
                                diff_mode=bool(targs.get("diff", False)),
                                agent=ag,
                            )
                except Exception as e:
                    buf_w.write(f"wait-resume error: {e}\n")
                    is_err = True
        if stopped_now:
            _send(_tool_response(req_id, "[SESSION_STOPPED] Background session stopped.", False), mode)
            return
        if not is_err:
            buf_w.write(
                "⏸▶ [USER_TAKEOVER_RESUMED] User clicked '继续自动' in the PiP preview HUD. "
                "Inspect the updated screen above, determine what the user did, and immediately "
                "continue executing the next step without asking the user to type '继续'.\n"
            )
        out_txt = buf_w.getvalue().strip()
        img_bytes = _extract_inline_image(out_txt, want_img) if not is_err else None
        _send(_tool_response(req_id, out_txt, is_err, img_bytes), mode)

    def _run_control_async(req_id: Any, targs: dict[str, Any], mode: str, bound: tuple) -> None:
        try:
            text, is_err = _handle_control_session_call(targs, ag, exec_lock, bound=bound)
        except Exception as e:
            text, is_err = f"■ session control error: {e}", True
        _send(_tool_response(req_id, text, is_err), mode)

    def _job_aborted_reason(job: _QueuedJob) -> str | None:
        with ctl_lock:
            cur_gen = cancel_gen[0]
        if closing.is_set() and not job.read_only:
            return "■ cancelled: MCP connection closed"
        if job.cancel_gen != cur_gen:
            return "■ aborted: background session was stopped while request was queued; refusing desktop fallback"
        if job.depends_on is not None:
            if not job.depends_on.session_id:
                return "■ cancelled: requested background session failed to start"
            job.bound_session_id = job.depends_on.session_id
            job.bound_rev = job.depends_on.rev
        if job.bound_session_id is not None:
            sess = ag.bg_session
            if (
                sess is None
                or not sess.is_alive()
                or sess.stopped_by_user
                or sess.session_id != job.bound_session_id
            ):
                return "■ aborted: bound background session stopped or changed while request was queued; refusing desktop fallback"
            if sess.paused or sess.takeover_rev != job.bound_rev:
                return "■ aborted: user takeover occurred while request was queued; refusing stale execution"
        return None

    def _exec_worker() -> None:
        while True:
            try:
                job = job_queue.get(timeout=0.1)
            except queue.Empty:
                if closing.is_set():
                    return
                continue
            if job is None:
                job_queue.task_done()
                break
            try:
                abort_msg = _job_aborted_reason(job)
                if abort_msg is not None:
                    _send(_tool_response(job.req_id, abort_msg, True), job.mode)
                    continue
                with exec_lock:
                    ag.finish_session_stop()
                    abort_msg = _job_aborted_reason(job)
                    if abort_msg is not None:
                        _send(_tool_response(job.req_id, abort_msg, True), job.mode)
                        continue
                    try:
                        epoch = ag.safety.stop_epoch if job.read_only and closing.is_set() else job.stop_epoch
                        with ag.safety.request(epoch):
                            resp = handle_request(job.req, ag, Config())
                    finally:
                        ag.finish_session_stop()
                    if job.cancel_gen != cancel_gen[0]:
                        resp = _tool_response(job.req_id, "■ request cancelled by session stop", True)
                    if (job.starts is not None and resp is not None
                            and not resp.get("result", {}).get("isError", True)
                            and ag.bg_session is not None and ag.bg_session.is_alive()):
                        job.starts.session_id = ag.bg_session.session_id
                        job.starts.rev = ag.bg_session.takeover_rev
                    if ag.bg_session is not None and ag.bg_session.stopped_by_user:
                        ag.close_session()
                if resp is not None:
                    _send(resp, job.mode)
            except Exception as exc:
                _send(_tool_response(job.req_id, f"■ request failed: {exc}", True), job.mode)
            finally:
                if job.starts is not None:
                    job.starts.complete = True
                job_queue.task_done()

    exec_thread = threading.Thread(target=_exec_worker, daemon=True, name="fc-mcp-exec")
    exec_thread.start()

    try:
        while True:
            try:
                req, mode = _read_message(in_stream)
            except Exception as e:
                _send({
                    "jsonrpc": "2.0", "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {e}"},
                }, "ndjson")
                continue
            if req is None:
                break
            if not isinstance(req, dict) or not isinstance(req.get("params", {}), dict):
                _send({"jsonrpc": "2.0", "id": req.get("id") if isinstance(req, dict) else None,
                       "error": {"code": -32600, "message": "Invalid request"}}, mode)
                continue
            method = req.get("method")
            req_id = req.get("id")
            params = req.get("params") or {}
            if method == "notifications/initialized" or (req_id is None and str(method or "").startswith("notifications/")):
                continue
            if method in ("initialize", "ping", "tools/list"):
                resp = handle_request(req, ag, Config())
                if resp is not None:
                    _send(resp, mode)
                continue
            if method == "tools/call":
                tname = str(params.get("name") or "")
                targs = params.get("arguments") or {}
                if not isinstance(targs, dict):
                    _send(_tool_response(req_id, "■ arguments must be an object", True), mode)
                    continue
                if tname == "fastcua_session":
                    act = str(targs.get("action") or "status")
                    if act == "status":
                        text, is_err = _handle_control_session_call(targs, ag, exec_lock)
                        _send(_tool_response(req_id, text, is_err), mode)
                        continue
                    if act == "stop":
                        pending_start = None
                        with ctl_lock:
                            cancel_gen[0] += 1
                        _drain_cancelled_jobs(
                            "■ aborted: background session stopped before queued request executed; refusing desktop fallback"
                        )
                        text, is_err = _handle_control_session_call(targs, ag, exec_lock)
                        _send(_tool_response(req_id, text, is_err), mode)
                        continue
                    if act in ("takeover", "resume"):
                        _spawn_control_thread(
                            _run_control_async,
                            (req_id, targs, mode, (ag.bg_session, getattr(ag.bg_session, "takeover_rev", 0))),
                            name=f"fc-mcp-{act}",
                        )
                        continue
                    if act == "wait-resume":
                        _spawn_control_thread(
                            _run_wait_resume,
                            (req_id, targs, mode, ag.bg_session),
                            name="fc-mcp-wait",
                        )
                        continue
                sess_now = ag.bg_session
                # A post-stop job can arrive before the old worker releases exec_lock.
                # Do not pin it to the session that is being disposed of.
                if ag.session_stop_pending or (sess_now is not None and sess_now.stopped_by_user):
                    sess_now = None
                explicit_desktop = str(targs.get("backend") or "").strip().lower() == "desktop"
                bound_sid = (
                    sess_now.session_id
                    if (sess_now is not None and not explicit_desktop and tname != "fastcua_session")
                    else None
                )
                bound_rev = int(sess_now.takeover_rev) if (sess_now is not None and bound_sid is not None) else 0
                with ctl_lock:
                    cur_gen = cancel_gen[0]
                starts = None
                depends_on = None
                if tname == "fastcua_session" and targs.get("action") == "start":
                    if not explicit_desktop:
                        starts = _SessionStart()
                    pending_start = starts
                elif (pending_start is not None and not pending_start.complete
                      and not explicit_desktop and tname != "fastcua_skills"):
                    depends_on = pending_start
                job = _QueuedJob(
                    req=req,
                    mode=mode,
                    req_id=req_id,
                    tname=tname,
                    cancel_gen=cur_gen,
                    stop_epoch=ag.safety.stop_epoch,
                    read_only=(tname == "fastcua_observe" and not _SESSION_PROPS.keys() & targs.keys()
                               and not targs.get("out")) or (tname == "fastcua_skills"
                                                              and targs.get("action", "list") == "list"),
                    bound_session_id=bound_sid,
                    bound_rev=bound_rev,
                    starts=starts,
                    depends_on=depends_on,
                )
                try:
                    job_queue.put_nowait(job)
                except queue.Full:
                    _send(_tool_response(req_id, "■ MCP execution queue is full; try again shortly", True), mode)
                continue
            resp = handle_request(req, ag, Config())
            if resp is not None:
                _send(resp, mode)
    finally:
        closing.set()
        ag.safety.kill()
        # Never block the input loop on a full queue. The consumer rejects writes on EOF.
        try:
            job_queue.put_nowait(None)
        except queue.Full:
            pass
        exec_thread.join(timeout=2.0)
        with ctl_lock:
            active_ctl = list(control_threads)
        for t in active_ctl:
            if t.is_alive():
                t.join(timeout=2.0)
        ag.close_session()
        ag.safety.stop()
        try:
            stop_sck()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(serve())
