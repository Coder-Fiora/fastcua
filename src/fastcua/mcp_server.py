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
import io
import json
import re
import sys
import threading
from pathlib import Path
from typing import Any

from .agent import Agent
from .capture import stop_sck
from .config import Config

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "fastcua", "version": "0.3.0"}

_SHOT_LINE_RE = re.compile(r"\|\s*screenshot:\s*(.+)$", re.M)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "fastcua_observe",
        "description": (
            "Observe the active macOS window (app, title, AX tree, numbered SoM controls, optional OCR, and inline screenshot). "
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
            },
        },
    },
    {
        "name": "fastcua_act",
        "description": (
            "Execute 1 to 6 semantic macOS GUI or script steps (supports `applescript`, optional `shell`, and L1 AX/OCR/VLM grounding) "
            "and optionally return post-action observation + screenshot. Reuses recent observe Perception when same window. "
            "Prefer `applescript` for scriptable macOS apps, or `label`/`som` over raw coordinates."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["steps"],
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "List of step dicts (action, label, target, role, near, index, som, roi, rel, xy, text, keys, expect...)",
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


def _call_tool(name: str, args: dict[str, Any], agent: Agent, cfg: Config) -> tuple[str, bool, bytes | None]:
    from . import cli

    argv: list[str]
    want_img = bool(cfg.mcp_inline_image if args.get("include_image") is None else args.get("include_image"))
    if name == "fastcua_observe":
        argv = ["observe", *_ocr_flags(args.get("ocr_mode")), *_shot_flags(args.get("shot"))]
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
                *_ocr_flags(args.get("ocr_mode")), *_shot_flags(args.get("shot"))]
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
    return out, (rc != 0), img_bytes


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


def serve() -> int:
    cfg = Config()
    agent = Agent(cfg, verbose=True, warmup=True)
    lock = threading.Lock()
    in_s = sys.stdin.buffer
    out_s = sys.stdout.buffer
    try:
        while True:
            try:
                req, mode = _read_message(in_s)
            except Exception as e:
                _write_message(out_s, {
                    "jsonrpc": "2.0", "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {e}"},
                }, "ndjson")
                continue
            if req is None:
                break
            with lock:
                resp = handle_request(req, agent, Config())
            if resp is not None:
                _write_message(out_s, resp, mode)
    finally:
        agent.safety.stop()
        try:
            stop_sck()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(serve())
