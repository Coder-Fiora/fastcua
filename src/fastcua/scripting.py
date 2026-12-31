"""macOS script auto-recognition, app scriptability probing, and AppleScript/JXA execution.

Two complementary layers (zero external dependencies):
1. Pre-screen deterministic router (`route_task`): recognizes high-confidence single-intent
   macOS tasks (open URL, volume/mute, dark mode, clipboard, notifications, Finder reveal,
   Spotlight mdfind, media controls) and executes them via native CLI/osascript with 0
   screenshots and 0 LLM tokens.
2. App-aware scriptability prober (`probe_app_scriptability`): inspects `.app/Contents/Info.plist`
   (`NSAppleScriptEnabled` / `OSAScriptingDefinition`), checks local Chromium CDP port 9222,
   and provides concise scripting hints to L2 planners, MCP hosts, and SDK users.
"""
from __future__ import annotations

import json
import os
import plistlib
import re
import shlex
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ScriptRoute:
    """A deterministic macOS script plan matched before taking any screenshot."""

    kind: str           # "shell" | "applescript"
    command: str        # shell command or AppleScript source
    category: str       # url | volume | appearance | clipboard | notify | finder | search | media
    reason: str
    dangerous: bool = False
    confidence: float = 0.95


@dataclass(frozen=True)
class ScriptCapability:
    """Scriptability metadata for a macOS application."""

    app: str
    bundle: str
    scriptable: bool
    methods: tuple[str, ...] = ()
    sdef_path: str | None = None
    cdp_port: int | None = None
    hint: str = ""

    def format_for_planner(self) -> str:
        if not self.scriptable and not self.cdp_port:
            return ""
        parts = [f"App {self.app or self.bundle} supports scripting: {', '.join(self.methods)}"]
        if self.cdp_port:
            parts.append(f"CDP listening on 127.0.0.1:{self.cdp_port}")
        if self.hint:
            parts.append(self.hint)
        return " | ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "app": self.app,
            "bundle": self.bundle,
            "scriptable": self.scriptable,
            "methods": list(self.methods),
            "sdef_path": self.sdef_path,
            "cdp_port": self.cdp_port,
            "hint": self.hint,
        }


# ------------------------------------------------------------------ Layer A: Pre-screen task router

# Multi-step / GUI-intent connectors: if present, do NOT short-circuit to a single script.
_COMPOUND_RE = re.compile(
    r"(?:然后|接着|并且|再去|再点|再输|并点击|并输入|并搜索|并发送|点击|单击|双击|右键|拖拽|拖动|滚动|截图|填写|登录|"
    r"\band\s+then\b|\bthen\s+(?:click|type|press|search|scroll|select|submit|fill|login)\b|"
    r"\b(?:click|double[- ]click|right[- ]click|drag|scroll|type\s+into|fill\s+in|log\s*in)\b)",
    re.I,
)

_URL_RE = re.compile(r"(https?://[^\s'\"<>]+)", re.I)

_BROWSER_ALIASES: dict[str, str] = {
    "safari": "Safari",
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "edge": "Microsoft Edge",
    "microsoft edge": "Microsoft Edge",
    "arc": "Arc",
    "brave": "Brave Browser",
    "firefox": "Firefox",
}


def _as_escape(s: str) -> str:
    """Escape a string literal for safe embedding inside AppleScript double quotes."""
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\r", "\\r").replace("\n", "\\n")


def _match_custom_rules(raw: str, rules_path: Path | None = None) -> ScriptRoute | None:
    """Match user-defined JSON rules in ~/.fastcua/script_rules.json (optional)."""
    p = Path(rules_path) if rules_path is not None else (Path.home() / ".fastcua" / "script_rules.json")
    if not p.is_file():
        return None
    try:
        rules = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(rules, list):
        return None
    for rule in rules:
        if not isinstance(rule, dict) or not rule.get("pattern") or not rule.get("command"):
            continue
        try:
            m = re.search(str(rule["pattern"]), raw, re.I)
        except re.error:
            continue
        if not m:
            continue
        kind = str(rule.get("kind", "applescript")).lower()
        if kind not in ("shell", "applescript"):
            continue
        cmd = str(rule["command"])
        for k, v in m.groupdict().items():
            val = v or ""
            safe = shlex.quote(val) if kind == "shell" else _as_escape(val)
            cmd = cmd.replace("{" + k + "}", safe)
        for idx, val in enumerate(m.groups(), start=1):
            sval = val or ""
            safe = shlex.quote(sval) if kind == "shell" else _as_escape(sval)
            cmd = cmd.replace(f"{{{idx}}}", safe)
        return ScriptRoute(
            kind=kind,
            command=cmd,
            category=str(rule.get("category", "custom")),
            reason=str(rule.get("reason", "matched custom rule")),
            dangerous=bool(rule.get("dangerous", False)),
        )
    return None


def route_task(task: str, *, rules_path: Path | None = None) -> ScriptRoute | None:
    """Recognize single-intent macOS tasks that can run directly via script without GUI."""
    raw = " ".join((task or "").strip().split())
    if not raw or len(raw) > 300:
        return None
    if _COMPOUND_RE.search(raw):
        return None
    custom = _match_custom_rules(raw, rules_path=rules_path)
    if custom is not None:
        return custom
    low = raw.lower()

    # 1. Open URL (optionally with a named browser)
    m_url = _URL_RE.search(raw)
    if m_url and re.search(r"(?:打开|访问|前往|跳转|\bopen\b|\bgo\s+to\b|\bvisit\b|\blaunch\b)", low):
        url = m_url.group(1).rstrip(".,;!?。，；！？)")
        browser = None
        for alias, app_name in _BROWSER_ALIASES.items():
            if re.search(rf"(?:用|在|\bwith\b|\bin\b)\s*{re.escape(alias)}\b", low):
                browser = app_name
                break
        if browser:
            cmd = f"open -a {shlex.quote(browser)} {shlex.quote(url)}"
            reason = f"open URL in {browser}"
        else:
            cmd = f"open {shlex.quote(url)}"
            reason = "open URL with default browser"
        return ScriptRoute("shell", cmd, "url", reason)

    # 2. Volume & mute controls
    if re.search(r"(?:取消静音|解除静音|\bunmute\b)", low):
        return ScriptRoute("applescript", "set volume without output muted", "volume", "unmute system audio")
    if re.search(r"(?:静音|关闭声音|关掉声音|\bmute(?:\s+(?:audio|sound|volume))?\b)", low):
        return ScriptRoute("applescript", "set volume with output muted", "volume", "mute system audio")
    m_vol = re.search(
        r"(?:音量|声音|\bvolume\b)[^0-9]{0,12}(\d{1,3})\s*%?|"
        r"(?:set|change)\s+volume\s+(?:to\s+)?(\d{1,3})\s*%?",
        low,
    )
    if m_vol:
        lvl = max(0, min(100, int(m_vol.group(1) or m_vol.group(2))))
        return ScriptRoute("applescript", f"set volume output volume {lvl}", "volume", f"set output volume to {lvl}%")

    # 3. Dark / Light mode appearance
    if re.search(r"(?:深色模式|暗黑模式|暗色模式|\bdark\s+mode\b)", low):
        if re.search(r"(?:关闭|退出|取消|\bdisable\b|\bturn\s+off\b|\boff\b)", low):
            val = "false"
            desc = "disable dark mode"
        elif re.search(r"(?:切换|\btoggle\b)", low):
            val = "not dark mode"
            desc = "toggle dark mode"
        else:
            val = "true"
            desc = "enable dark mode"
        return ScriptRoute(
            "applescript",
            f'tell application "System Events" to tell appearance preferences to set dark mode to {val}',
            "appearance",
            desc,
        )
    if re.search(r"(?:浅色模式|亮色模式|日间模式|\blight\s+mode\b)", low):
        return ScriptRoute(
            "applescript",
            'tell application "System Events" to tell appearance preferences to set dark mode to false',
            "appearance",
            "switch to light mode",
        )

    # 4. Clipboard read / write
    if re.search(r"^(?:读取|查看|获取|显示)?\s*(?:系统)?剪贴板(?:内容)?$|"
                 r"^(?:get|read|show|print)\s+(?:the\s+)?clipboard(?:\s+contents?)?$", low):
        return ScriptRoute("shell", "pbpaste", "clipboard", "read macOS clipboard via pbpaste")
    m_copy = re.match(
        r"^(?:把|将)\s*(.+?)\s*(?:复制到|拷贝到|写入)(?:系统)?剪贴板$|"
        r"^(?:copy|put)\s+['\"]?(.+?)['\"]?\s+(?:to|into)\s+(?:the\s+)?clipboard$",
        raw,
        re.I,
    )
    if m_copy:
        payload = (m_copy.group(1) or m_copy.group(2) or "").strip()
        if payload:
            return ScriptRoute(
                "shell",
                f"printf %s {shlex.quote(payload)} | pbcopy",
                "clipboard",
                "write text to macOS clipboard via pbcopy",
            )

    # 5. macOS Notification
    m_notif = re.match(
        r"^(?:发送?|弹一个?|显示)(?:系统)?通知[：:\s]+(.+)$|"
        r"^(?:send\s+(?:a\s+)?)?notify(?:\s+me)?[：:\s]+(.+)$",
        raw,
        re.I,
    )
    if m_notif:
        body = (m_notif.group(1) or m_notif.group(2) or "").strip()
        if body:
            esc = _as_escape(body)
            return ScriptRoute(
                "applescript",
                f'display notification "{esc}" with title "fastcua"',
                "notify",
                "display macOS notification",
            )

    # 6. Open / Reveal local path in Finder
    m_path = re.search(r"(~(?:/[^\s'\"<>]*)?|/(?:Users|Applications|System|Library|tmp|var|opt)/[^\s'\"<>]*)", raw)
    if m_path and re.search(r"(?:打开|显示|定位|在\s*finder|\bopen\b|\breveal\b|\bshow\s+in\s+finder\b)", low):
        p_raw = m_path.group(1).rstrip(".,;!?。，；！？)")
        p_exp = os.path.expanduser(p_raw)
        reveal = bool(re.search(r"(?:定位|显示在|\breveal\b|\bshow\s+in\s+finder\b)", low))
        flag = "-R " if reveal else ""
        return ScriptRoute(
            "shell",
            f"open {flag}{shlex.quote(p_exp)}",
            "finder",
            f"{'reveal' if reveal else 'open'} path in Finder",
        )

    # 7. Spotlight file search via mdfind
    m_find = re.match(
        r"^(?:查找|搜索)(?:文件名包含|名为|叫)?\s*['\"]?([^\s'\"]{2,60})['\"]?\s*(?:的文件)?$|"
        r"^(?:find|search)\s+files?\s+(?:named|matching)\s+['\"]?([^\s'\"]{2,60})['\"]?$",
        raw,
        re.I,
    )
    if m_find:
        q = (m_find.group(1) or m_find.group(2) or "").strip()
        if q:
            return ScriptRoute(
                "shell",
                f"mdfind -name {shlex.quote(q)} | head -n 20",
                "search",
                f"Spotlight file search for {q!r}",
            )

    # 8. Music / Spotify media control
    if re.search(r"(?:音乐|歌曲|播放|spotify|\bmusic\b)", low):
        target_app = "Spotify" if "spotify" in low else "Music"
        if re.search(r"(?:下一首|切歌|\bnext\s+track\b|\bskip\b)", low):
            return ScriptRoute("applescript", f'tell application "{target_app}" to next track', "media", f"{target_app} next track")
        if re.search(r"(?:上一首|\bprevious\s+track\b)", low):
            return ScriptRoute("applescript", f'tell application "{target_app}" to previous track', "media", f"{target_app} previous track")
        if re.search(r"(?:暂停|\bpause\b)", low):
            return ScriptRoute("applescript", f'tell application "{target_app}" to pause', "media", f"{target_app} pause")
        if re.search(r"(?:继续播放|恢复播放|开始播放|\bplay\b|\bresume\b)", low):
            return ScriptRoute("applescript", f'tell application "{target_app}" to play', "media", f"{target_app} play")

    # 9. Apple Notes: create a quick note directly via AppleScript
    m_note = re.match(
        r"^(?:在)?备忘录(?:里|中)?(?:新建|创建|添加|记)(?:一条|一个)?(?:笔记|内容)?(?:，|,|\s)*(?:内容(?:是|为)[：:\s]*|[：:\s]+)(.+)$|"
        r"^(?:create|add|new)\s+(?:a\s+)?note\s+(?:in\s+notes\s+)?(?:saying|with\s+text|content)?[：:\s]+(.+)$",
        raw,
        re.I,
    )
    if m_note:
        body = (m_note.group(1) or m_note.group(2) or "").strip()
        if body:
            esc = _as_escape(body)
            return ScriptRoute(
                "applescript",
                f'tell application "Notes" to make new note at folder "Notes" with properties {{body:"{esc}"}}',
                "notes",
                "create note in Apple Notes",
            )

    # 10. Safari / Chrome active tab URL & title
    m_tab = re.search(
        r"(?:获取|查看|读取)(?:\s*(safari|chrome|google chrome|edge|brave|arc))?\s*(?:当前)?(?:标签页|网页|网址|链接|url)|"
        r"\b(?:get|read|show)\s+(?:the\s+)?(?:current\s+)?(?:(safari|chrome|edge|brave|arc)\s+)?(?:tab|url)\b",
        low,
    )
    if m_tab:
        b_alias = (m_tab.group(1) or m_tab.group(2) or "safari").strip().lower()
        b_app = _BROWSER_ALIASES.get(b_alias, "Safari")
        if b_app == "Safari":
            code = 'tell application "Safari" to return (name of current tab of front window) & " | " & (URL of current tab of front window)'
        else:
            code = f'tell application "{b_app}" to return (title of active tab of front window) & " | " & (URL of active tab of front window)'
        return ScriptRoute("applescript", code, "browser_tab", f"read active tab URL/title from {b_app}")

    # 11. Apple Mail unread count
    if re.search(r"^(?:查看|检查|获取)?(?:邮件)?未读(?:邮件)?(?:数量|数)?$|^(?:check|get|count)\s+unread\s+(?:mail|emails?)$", low):
        return ScriptRoute(
            "applescript",
            'tell application "Mail" to return unread count of inbox',
            "mail",
            "check unread inbox count in Apple Mail",
        )

    # 12. Apple Calendar today's events
    if re.search(r"^(?:查看|获取)?今天(?:的|有什么)?(?:日程|日历|安排|会议)$|^(?:what(?:'s| is)\s+on\s+my\s+calendar\s+today|show\s+today(?:'s)?\s+(?:events|calendar|schedule))$", low):
        code = (
            'set t0 to current date\n'
            'set time of t0 to 0\n'
            'set t1 to t0 + (1 * days)\n'
            'set outList to {}\n'
            'tell application "Calendar"\n'
            '  repeat with c in calendars\n'
            '    repeat with e in (every event of c whose start date >= t0 and start date < t1)\n'
            '      set end of outList to (summary of e as text) & " @ " & (start date of e as text)\n'
            '    end repeat\n'
            '  end repeat\n'
            'end tell\n'
            'return outList'
        )
        return ScriptRoute("applescript", code, "calendar", "list today's events from Apple Calendar")

    return None


# ------------------------------------------------------------------ Layer B: App scriptability prober

_CURATED_APPS: dict[str, tuple[tuple[str, ...], str]] = {
    "com.apple.finder": (
        ("applescript", "shell"),
        'Finder supports AppleScript (e.g. `tell application "Finder" to get POSIX path of (target of front window as alias)` or `open` CLI).',
    ),
    "com.apple.safari": (
        ("applescript",),
        'Safari supports AppleScript (get/set URL of current tab, open location, `do JavaScript`).',
    ),
    "com.google.chrome": (
        ("applescript", "cdp"),
        'Chrome supports AppleScript (`URL of active tab of front window`, `open location`, `execute javascript`).',
    ),
    "com.brave.browser": (
        ("applescript", "cdp"),
        'Brave supports Chrome-compatible AppleScript (`active tab of front window`, `open location`).',
    ),
    "com.microsoft.edgemac": (
        ("applescript", "cdp"),
        'Edge supports Chrome-compatible AppleScript (`active tab of front window`, `open location`).',
    ),
    "company.thebrowser.browser": (
        ("applescript", "cdp"),
        'Arc supports AppleScript (`URL of active tab of front window`, `make new tab`).',
    ),
    "com.apple.notes": (
        ("applescript",),
        'Notes supports AppleScript (create/list/read notes directly without clicking UI).',
    ),
    "com.apple.mail": (
        ("applescript",),
        'Mail supports AppleScript (read inbox/unread messages, create outgoing draft).',
    ),
    "com.apple.ical": (
        ("applescript",),
        'Calendar supports AppleScript (query/create events directly).',
    ),
    "com.apple.terminal": (
        ("applescript", "shell"),
        'Terminal supports AppleScript (`do script "..." in front window`).',
    ),
    "com.googlecode.iterm2": (
        ("applescript", "shell"),
        'iTerm2 supports AppleScript (`write text` to current session).',
    ),
    "com.apple.music": (
        ("applescript",),
        'Music supports AppleScript (play, pause, next track, name of current track).',
    ),
    "com.spotify.client": (
        ("applescript",),
        'Spotify supports AppleScript (play, pause, next track, name of current track).',
    ),
    "com.apple.textedit": (
        ("applescript",),
        'TextEdit supports AppleScript (read/write document text directly).',
    ),
}

_CURATED_APP_NAMES: dict[str, str] = {
    "finder": "com.apple.finder",
    "访达": "com.apple.finder",
    "safari": "com.apple.safari",
    "safari浏览器": "com.apple.safari",
    "chrome": "com.google.chrome",
    "google chrome": "com.google.chrome",
    "brave": "com.brave.browser",
    "brave browser": "com.brave.browser",
    "edge": "com.microsoft.edgemac",
    "microsoft edge": "com.microsoft.edgemac",
    "arc": "company.thebrowser.browser",
    "notes": "com.apple.notes",
    "备忘录": "com.apple.notes",
    "mail": "com.apple.mail",
    "邮件": "com.apple.mail",
    "calendar": "com.apple.ical",
    "日历": "com.apple.ical",
    "terminal": "com.apple.terminal",
    "终端": "com.apple.terminal",
    "iterm": "com.googlecode.iterm2",
    "iterm2": "com.googlecode.iterm2",
    "music": "com.apple.music",
    "音乐": "com.apple.music",
    "spotify": "com.spotify.client",
    "textedit": "com.apple.textedit",
    "文本编辑": "com.apple.textedit",
}

_CHROMIUM_BUNDLES = {
    "com.google.chrome",
    "com.brave.browser",
    "com.microsoft.edgemac",
    "company.thebrowser.browser",
}

_PLIST_CACHE: dict[str, tuple[bool, str | None]] = {}
_CDP_CACHE: tuple[float, int | None] = (0.0, None)
_SCRIPTABILITY_CACHE: dict[tuple[str, str, int | None, bool], tuple[float, ScriptCapability]] = {}
_SCRIPTABILITY_TTL_S = 15.0


def _find_app_bundle_path(app: str, bundle: str, pid: int | None = None) -> Path | None:
    """Locate the `.app` bundle directory without spawning subprocesses."""
    if pid:
        try:
            from AppKit import NSRunningApplication
            ra = NSRunningApplication.runningApplicationWithProcessIdentifier_(int(pid))
            if ra is not None:
                u = ra.bundleURL()
                if u is not None:
                    p = Path(str(u.path()))
                    if p.exists():
                        return p
        except Exception:
            pass
    if app:
        clean = app[:-4] if app.lower().endswith(".app") else app
        for base in (
            Path("/Applications"),
            Path("/System/Applications"),
            Path("/System/Applications/Utilities"),
            Path("/System/Library/CoreServices"),
            Path.home() / "Applications",
        ):
            cand = base / f"{clean}.app"
            try:
                if cand.is_dir():
                    return cand
            except OSError:
                continue
    return None


def _inspect_app_plist(app_path: Path) -> tuple[bool, str | None]:
    """Read Info.plist to check NSAppleScriptEnabled / OSAScriptingDefinition (.sdef)."""
    key = str(app_path)
    if key in _PLIST_CACHE:
        return _PLIST_CACHE[key]
    plist_path = app_path / "Contents" / "Info.plist"
    scriptable = False
    sdef_path: str | None = None
    try:
        if plist_path.is_file():
            with plist_path.open("rb") as f:
                data = plistlib.load(f)
            enabled = data.get("NSAppleScriptEnabled")
            if isinstance(enabled, bool):
                scriptable = enabled
            elif isinstance(enabled, str):
                scriptable = enabled.strip().lower() in ("yes", "true", "1")
            sdef = data.get("OSAScriptingDefinition")
            if isinstance(sdef, str) and sdef.strip():
                scriptable = True
                cand = app_path / "Contents" / "Resources" / sdef.strip()
                sdef_path = str(cand) if cand.exists() else sdef.strip()
    except Exception:
        pass
    _PLIST_CACHE[key] = (scriptable, sdef_path)
    return scriptable, sdef_path


def _detect_cdp_port(ports: tuple[int, ...] = (9222, 9229)) -> int | None:
    """Quick (<25ms) localhost probe for an active Chromium DevTools Protocol port."""
    global _CDP_CACHE
    now = time.monotonic()
    if now - _CDP_CACHE[0] < 10.0:
        return _CDP_CACHE[1]
    found: int | None = None
    for port in ports:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.02):
                found = port
                break
        except OSError:
            continue
    _CDP_CACHE = (now, found)
    return found


def probe_app_scriptability(
    app: str = "",
    bundle: str = "",
    pid: int | None = None,
    *,
    check_cdp: bool = True,
) -> ScriptCapability:
    """Detect whether the given macOS app supports AppleScript/JXA/CDP scripting."""
    cache_key = (app or "", bundle or "", pid, bool(check_cdp))
    now = time.monotonic()
    cached = _SCRIPTABILITY_CACHE.get(cache_key)
    if cached is not None and (now - cached[0]) < _SCRIPTABILITY_TTL_S:
        return cached[1]

    b_low = (bundle or "").strip().lower()
    a_low = (app or "").strip().lower()
    if a_low.endswith(".app"):
        a_low = a_low[:-4]
    if not b_low and a_low in _CURATED_APP_NAMES:
        b_low = _CURATED_APP_NAMES[a_low]
    methods: list[str] = []
    hint = ""
    scriptable = False
    sdef_path: str | None = None
    cdp_port: int | None = None

    if b_low in _CURATED_APPS:
        c_methods, c_hint = _CURATED_APPS[b_low]
        scriptable = True
        methods.extend(m for m in c_methods if m != "cdp")
        hint = c_hint

    app_path = _find_app_bundle_path(app, bundle, pid)
    if app_path is not None:
        pl_ok, sdef = _inspect_app_plist(app_path)
        if pl_ok:
            scriptable = True
            if "applescript" not in methods:
                methods.append("applescript")
            if "jxa" not in methods:
                methods.append("jxa")
            sdef_path = sdef
            if not hint:
                hint = f'{app or app_path.stem} exposes a macOS scripting dictionary (AppleScript/JXA).'

    if check_cdp and (b_low in _CHROMIUM_BUNDLES or "chrome" in b_low or "chromium" in b_low):
        cdp_port = _detect_cdp_port()
        if cdp_port is not None and "cdp" not in methods:
            methods.append("cdp")

    cap = ScriptCapability(
        app=app,
        bundle=bundle,
        scriptable=scriptable,
        methods=tuple(methods),
        sdef_path=sdef_path,
        cdp_port=cdp_port,
        hint=hint,
    )
    if len(_SCRIPTABILITY_CACHE) > 128:
        _SCRIPTABILITY_CACHE.clear()
    _SCRIPTABILITY_CACHE[cache_key] = (now, cap)
    return cap


# ------------------------------------------------------------------ Layer C: Safe osascript executor

def run_applescript(script: str, *, language: str = "applescript", timeout_s: float = 15.0) -> tuple[bool, str]:
    """Execute AppleScript or JXA via `osascript` without invoking a shell."""
    code = (script or "").strip()
    if not code:
        return False, "applescript requires non-empty script in text"
    lang = (language or "applescript").strip().lower()
    if code.lower().startswith("jxa:"):
        lang = "javascript"
        code = code[4:].strip()
    cmd = ["osascript"]
    if lang in ("jxa", "js", "javascript"):
        cmd.extend(["-l", "JavaScript"])
    cmd.extend(["-e", code])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        out = ((proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")).strip()
        if len(out) > 800:
            out = out[:800] + "...(truncated)"
        ok = proc.returncode == 0
        return ok, out or ("ok" if ok else f"exit {proc.returncode}")
    except Exception as e:
        return False, f"osascript error: {e}"


def check_automation_permission(timeout_s: float = 3.0) -> tuple[bool, str]:
    """Check whether osascript can talk to System Events (macOS Automation permission)."""
    try:
        proc = subprocess.run(
            ["osascript", "-e", 'tell application "System Events" to return name of first process whose frontmost is true'],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0:
            return True, (proc.stdout or "").strip() or "ok"
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        return False, f"{err} (System Settings > Privacy & Security > Automation)"
    except Exception as e:
        return False, f"{e}"

