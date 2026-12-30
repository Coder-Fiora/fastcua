"""Pure-vision high-frequency Computer Use loop for unfamiliar UI, Canvas, games, and Aim Trainer.

Bypasses AX tree traversal, Vision OCR, AppleScript probing, and post-action settle waits:
  1. Compact RIL output protocol (~6-9 tokens per click vs ~50-80 JSON/tool tokens)
  2. Token-by-token SSE streaming + live streaming action execution (type while generating)
  3. Ahead-of-Time (AOT) background compaction of older screenshots to low-res thumbnails
  4. Background ScreenCaptureKit (60 FPS) + fast frame-diff change detection
  5. Behavior prompting with elapsed `dt=<ms>ms` since the previous action
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
import re
import time
from typing import Callable, Iterator

import numpy as np

from . import vlm
from .actions import Input
from .capture import (
    ScreenLockedError,
    capture,
    capture_active_window,
    capture_fast_thumb,
    start_sck,
    virtual_screen,
)
from .config import Config
from .geometry import Frame, Rect
from .ril import RILAction, RILStreamParser, RILTypeDelta, build_ril_system_prompt, to_screen_xy
from .safety import Aborted, Safety
from .stability import diff, thumb
from .telemetry import RunLog


@dataclass
class BackendChoice:
    backend: str  # "desktop" | "cdp" | "pid" | "vm"
    url: str | None = None
    app: str | None = None
    vm_url: str | None = None
    vm_name: str | None = None
    reason: str = ""
    auto: bool = False
    url_from_default: bool = False


_BROWSER_APP_NAMES = {"chrome", "google chrome", "edge", "microsoft edge", "arc", "brave", "brave browser", "chromium"}

_APP_ALIASES: tuple[tuple[str, str], ...] = (
    ("blender", "Blender"),
    ("visual studio code", "Visual Studio Code"),
    ("vscode", "Visual Studio Code"),
    ("vs code", "Visual Studio Code"),
    ("cursor", "Cursor"),
    ("xcode", "Xcode"),
    ("figma", "Figma"),
    ("photoshop", "Adobe Photoshop"),
    ("keynote", "Keynote"),
    ("numbers", "Numbers"),
    ("pages", "Pages"),
    ("powerpoint", "Microsoft PowerPoint"),
    ("excel", "Microsoft Excel"),
    ("word", "Microsoft Word"),
    ("obsidian", "Obsidian"),
    ("notion", "Notion"),
    ("slack", "Slack"),
    ("discord", "Discord"),
    ("telegram", "Telegram"),
    ("spotify", "Spotify"),
    ("wechat", "WeChat"),
    ("微信", "WeChat"),
    ("飞书", "Lark"),
    ("lark", "Lark"),
    ("钉钉", "DingTalk"),
    ("dingtalk", "DingTalk"),
    ("备忘录", "Notes"),
    ("notes", "Notes"),
    ("访达", "Finder"),
    ("finder", "Finder"),
    ("终端", "Terminal"),
    ("terminal", "Terminal"),
    ("计算器", "Calculator"),
    ("calculator", "Calculator"),
    ("日历", "Calendar"),
    ("calendar", "Calendar"),
    ("邮件", "Mail"),
    ("mail", "Mail"),
    ("文本编辑", "TextEdit"),
    ("textedit", "TextEdit"),
    ("系统设置", "System Settings"),
    ("system settings", "System Settings"),
)

_SITE_ENTRY_HOST_PARTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("github", ("github", "com")),
    ("bilibili", ("www", "bilibili", "com")),
    ("b站", ("www", "bilibili", "com")),
    ("哔哩哔哩", ("www", "bilibili", "com")),
    ("youtube", ("www", "youtube", "com")),
    ("知乎", ("www", "zhihu", "com")),
    ("小红书", ("www", "xiaohongshu", "com")),
    ("淘宝", ("www", "taobao", "com")),
    ("京东", ("www", "jd", "com")),
    ("百度", ("www", "baidu", "com")),
    ("google", ("www", "google", "com")),
    ("谷歌", ("www", "google", "com")),
    ("bing", ("www", "bing", "com")),
    ("必应", ("www", "bing", "com")),
    ("duckduckgo", ("duckduckgo", "com")),
)

_GENERIC_WEB_KEYWORDS: tuple[str, ...] = (
    "浏览器", "网页", "网站", "网址", "browser", "website", "webpage", "chrome",
)

_BROWSER_SEARCH_RE = re.compile(
    r"(?:(?:用|在|打开)?\s*(?:浏览器|chrome|网页|网站|谷歌|google|百度|baidu|必应|bing|duckduckgo)\s*(?:里|中|上|来|去)?\s*(?:搜索|搜一下|搜|查一下|查询|查找)"
    r"|(?<![a-z0-9])search\b.*\b(?:on|in|via)\s+(?:the\s+)?(?:browser|web|chrome|google|bing|baidu|duckduckgo)(?![a-z0-9])"
    r"|(?<![a-z0-9])(?:in|on|via)\s+(?:the\s+)?(?:browser|web|chrome|google|bing|baidu|duckduckgo)\s+search(?![a-z0-9]))",
    re.I,
)
_VM_ZH_EXEC_RE = re.compile(
    r"(?:(?:在|进|到|用)[^，。！？\n搜索查找浏览器网页网站]{0,16}?(?:虚拟机|沙盒|(?<![a-z0-9])vm(?![a-z0-9])|(?<![a-z0-9])virtual\s+machine(?![a-z0-9]))"
    r"|(?:虚拟机|沙盒|(?<![a-z0-9])vm|(?<![a-z0-9])virtual\s+machine)\s*(?:里|中|上|内))",
    re.I,
)
_VM_ZH_NOUNS = ("虚拟机", "沙盒")
_VM_EN_EXEC_RE = re.compile(
    r"(?<![a-z0-9])(?:in|inside|within|on|via)\s+(?:(?!(?:search|google|bing|baidu|duckduckgo|browser|chrome|web)\b)[a-z0-9_'().-]+\s+){0,6}(?:vm|virtual\s+machine|sandbox|lume|tart)(?![a-z0-9])",
    re.I,
)
_VM_EN_RE = re.compile(r"(?<![a-z0-9])(?:vm|virtual\s+machine|lume|tart|sandbox)(?![a-z0-9])", re.I)
_INFO_QUERY_RE = re.compile(
    r"(?:搜索|查一下|查询|查找|教程|文档|介绍|是什么|怎么装|怎么用|攻略|区别|"
    r"(?<![a-z0-9])(?:search|tutorial|docs|documentation|guide|how\s+to|what\s+is)(?![a-z0-9]))",
    re.I,
)
_CONTENT_VERB_RE = re.compile(
    r"(?:运行|执行|粘贴|写入|输入|保存|复制|记录|发送|写|"
    r"(?<![a-z0-9])(?:run|exec|execute|paste|write|type|save|copy|send)(?![a-z0-9]))",
    re.I,
)
_BROWSE_VERB_RE = re.compile(
    r"(?:访问|打开网页|打开网站|浏览|去往|"
    r"(?<![a-z0-9])(?:visit|browse|navigate|open\s+web|open\s+site)(?![a-z0-9]))",
    re.I,
)
_URL_SUFFIX_CHARS = r"[^\s\"'<>，。、；！？【】《》（）]*"
_URL_RE = re.compile(
    r"(https?://[A-Za-z0-9._~:\[\]@!$&'()*+,;=%-]+(?:(?:/|\?|#)" + _URL_SUFFIX_CHARS + r")?)",
    re.I,
)
_BARE_HOST_RE = re.compile(
    r"(?<![a-z0-9._@/-])((?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,24})"
    r"(?::(\d{1,5}))?((?:/|\?|#)" + _URL_SUFFIX_CHARS + r")?(?![a-z0-9.-])",
    re.I,
)
_MULTI_TLDS = frozenset({
    "co.uk", "org.uk", "ac.uk", "gov.uk",
    "co.jp", "ne.jp", "or.jp", "ac.jp",
    "com.cn", "net.cn", "org.cn", "gov.cn", "edu.cn",
    "com.hk", "com.tw", "com.au", "com.sg", "co.kr", "com.br",
})
_SINGLE_TLDS = frozenset({
    "com", "org", "net", "io", "ai", "dev", "cn", "jp", "uk", "de", "fr",
    "edu", "gov", "gg", "tv", "co", "me", "info", "xyz", "site", "shop",
    "cloud", "tech", "cc", "to", "la", "ca", "au", "eu", "us",
    "kr", "tw", "hk", "sg",
})
_TRAILING_URL_PUNCT = ".,;:!?)'\"，。、；！？】》）"


def _has_vm_execution_intent(task_low: str) -> bool:
    """Return True when the task explicitly asks to execute inside a VM/sandbox (vs searching VM tutorials)."""
    m_vm_exec = _VM_ZH_EXEC_RE.search(task_low) or _VM_EN_EXEC_RE.search(task_low)
    m_bs = _BROWSER_SEARCH_RE.search(task_low)
    if m_vm_exec is not None:
        if m_bs is None or m_vm_exec.start() < m_bs.start():
            return True
        between = task_low[m_bs.end():m_vm_exec.start()]
        if re.search(r"(?:如何|怎么|怎样|教程|攻略|方法|(?<![a-z0-9])(?:how\s+to|tutorial|guide|what\s+is)(?![a-z0-9]))", between, re.I):
            return False
        return True
    if m_bs is not None:
        return False
    mentions_vm = any(n in task_low for n in _VM_ZH_NOUNS) or bool(_VM_EN_RE.search(task_low))
    if not mentions_vm:
        return False
    # Exclude informational/search tasks such as "搜索 VM 教程" or "search lume docs"
    if _INFO_QUERY_RE.search(task_low):
        if re.search(r"\b(?:in|inside|within|on|via)\b[^,;!?\n]*\b(?:vm|virtual machine|sandbox)\b", task_low, re.I):
            raise ValueError("Ambiguous VM location; specify --backend vm or an explicit search backend")
        return False
    return True


def _iter_url_spans(task: str) -> list[tuple[str, int, int]]:
    """Find valid explicit URLs or bare domains with their (url, start, end) spans in task text."""
    from urllib.parse import urlsplit

    t = task or ""
    if not t.strip():
        return []

    spans: list[tuple[str, int, int]] = []
    for m_url in _URL_RE.finditer(t):
        raw = m_url.group(1)
        cand = raw.rstrip(_TRAILING_URL_PUNCT)
        sp = urlsplit(cand)
        if sp.scheme.lower() in ("http", "https") and sp.netloc:
            spans.append((cand, m_url.start(1), m_url.start(1) + len(cand)))

    scheme = "https"
    for m in _BARE_HOST_RE.finditer(t):
        s0, e0 = m.start(1), m.end()
        if any(not (e0 <= a or s0 >= b) for _, a, b in spans):
            continue
        host = m.group(1)
        port_s = m.group(2)
        raw_suffix = m.group(3) or ""
        suffix = raw_suffix.rstrip(_TRAILING_URL_PUNCT)
        labels = host.lower().split(".")
        if len(labels) < 2:
            continue
        tld2 = f"{labels[-2]}.{labels[-1]}" if len(labels) >= 3 else ""
        tld1 = labels[-1]
        if tld2 not in _MULTI_TLDS and tld1 not in _SINGLE_TLDS:
            continue
        if port_s:
            port_n = int(port_s)
            if not (1 <= port_n <= 65535):
                continue
            cand = f"{scheme}://{host}:{port_n}{suffix}"
        else:
            cand = f"{scheme}://{host}{suffix}"
        trim = len(raw_suffix) - len(suffix)
        spans.append((cand, s0, e0 - trim))

    spans.sort(key=lambda item: item[1])
    return spans


def _extract_url_from_task(task: str) -> str | None:
    """Extract a valid explicit URL or bare domain (with optional port/path/query) from task text.

    Preserves Unicode paths/queries after `/`, `?`, or `#` while stopping cleanly before trailing
    CJK text attached directly to a host, and rejects email addresses or unrecognized TLDs.
    """
    spans = _iter_url_spans(task)
    return spans[0][0] if spans else None


def _strip_url_spans(task: str, spans: list[tuple[str, int, int]]) -> str:
    if not spans:
        return task
    parts: list[str] = []
    pos = 0
    for _, start, end in spans:
        if start > pos:
            parts.append(task[pos:start])
        parts.append(" ")
        pos = max(pos, end)
    if pos < len(task):
        parts.append(task[pos:])
    return "".join(parts)


def _match_site_entry_url(task_low: str) -> tuple[str | None, str | None]:
    scheme = "https"
    for kw, parts in _SITE_ENTRY_HOST_PARTS:
        matched = (
            bool(re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", task_low))
            if kw.isascii()
            else (kw in task_low)
        )
        if matched:
            return f"{scheme}://{'.'.join(parts)}", kw
    return None, None


def _scan_installed_apps() -> list[str]:
    names: list[str] = []
    for root in (Path("/Applications"), Path("/System/Applications")):
        try:
            if not root.is_dir():
                continue
            for p in root.iterdir():
                if p.suffix == ".app" and len(p.stem) >= 3:
                    names.append(p.stem)
        except OSError:
            continue
        except Exception:
            pass
    return names


def _match_app_in_task(task_low: str, installed_apps: list[str] | None = None) -> str | None:
    for alias, canonical in _APP_ALIASES:
        if alias.isascii():
            if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", task_low):
                return canonical
        elif alias in task_low:
            return canonical
    for stem in (installed_apps if installed_apps is not None else _scan_installed_apps()):
        low = stem.lower()
        if low in _BROWSER_APP_NAMES:
            continue
        if re.search(rf"(?<![a-z0-9]){re.escape(low)}(?![a-z0-9])", task_low):
            return stem
    return None


def auto_select_backend(
    task: str,
    *,
    backend: str | None = None,
    default_backend: str = "auto",
    url: str | None = None,
    app: str | None = None,
    cdp_port: int | None = None,
    headless: bool = False,
    vm_url: str | None = None,
    vm_name: str | None = None,
    vm_token: str | None = None,
    vm_allow_insecure_http: bool | None = None,
    virtual_display: bool = False,
    window_id: int | None = None,
    default_vm_url: str | None = None,
    default_vm_name: str | None = None,
    default_cdp_url: str | None = None,
    region: Rect | None = None,
    full: bool = False,
    installed_apps: list[str] | None = None,
) -> BackendChoice:
    """Resolve execution backend (`cdp` / `pid` / `vm` / `desktop`) from explicit options, config default, and task intent."""
    explicit_be = (backend or "").lower().strip() or None
    default_be = (default_backend or "auto").lower().strip() or "auto"
    valid_backends = {"auto", "desktop", "cdp", "pid", "vm"}
    if explicit_be is not None and explicit_be not in valid_backends:
        raise ValueError(f"unsupported backend {explicit_be!r} (expected auto|desktop|cdp|pid|vm)")
    if default_be not in valid_backends:
        raise ValueError(f"unsupported default_backend {default_be!r} (expected auto|desktop|cdp|pid|vm)")

    if url is not None and not url.strip():
        raise ValueError("--url cannot be empty or whitespace-only")
    if app is not None and not app.strip():
        raise ValueError("--app cannot be empty or whitespace-only")
    if vm_url is not None and not vm_url.strip():
        raise ValueError("--vm-url cannot be empty or whitespace-only")
    if vm_name is not None and not vm_name.strip():
        raise ValueError("--vm-name cannot be empty or whitespace-only")
    url = (url or "").strip() or None
    app = (app or "").strip() or None
    vm_url = (vm_url or "").strip() or None
    vm_name = (vm_name or "").strip() or None
    vm_token = (vm_token or "").strip() or None
    default_vm_url = (default_vm_url or "").strip() or None
    default_vm_name = (default_vm_name or "").strip() or None
    default_cdp_url = (default_cdp_url or "").strip() or None

    if vm_url and vm_name:
        raise ValueError("--vm-url and --vm-name are mutually exclusive; specify only one VM target")

    t = (task or "").strip()
    url_spans = _iter_url_spans(t)
    extracted_url = url_spans[0][0] if url_spans else None
    non_url_low = f" {_strip_url_spans(t, url_spans).lower()} "
    t_low = f" {t.lower()} "

    has_desktop_scope = (region is not None) or bool(full)
    if window_id is not None:
        if type(window_id) is not int or not 0 < window_id < 2**32:
            raise ValueError("--window-id requires a positive 32-bit integer")
        if not app or virtual_display or explicit_be not in (None, "auto", "pid"):
            raise ValueError("--window-id requires --app and the pid backend without --virtual-display")
    app_is_browser = bool(window_id is None and app and app.lower().strip() in _BROWSER_APP_NAMES)
    has_vm_flags = bool(vm_url or vm_name or vm_token or vm_allow_insecure_http)
    has_cdp_flags = bool(url or (cdp_port is not None) or headless or app_is_browser)
    has_pid_flags = bool((app and not app_is_browser) or virtual_display)

    active_families: list[str] = []
    if has_desktop_scope:
        active_families.append("desktop (--region/--full)")
    if has_vm_flags:
        active_families.append("vm (--vm-url/--vm-name/--vm-token/--vm-allow-insecure-http)")
    if has_cdp_flags:
        active_families.append("cdp (--url/--cdp-port/--headless/browser --app)")
    if has_pid_flags:
        active_families.append("pid (--app/--virtual-display)")
    if len(active_families) > 1:
        raise ValueError(f"Conflicting backend options: {' vs '.join(active_families)}")

    def _infer_cdp_url(*, fallback_default: bool = True) -> tuple[str | None, bool]:
        if url:
            return url, False
        if extracted_url:
            return extracted_url, False
        site_url, _ = _match_site_entry_url(t_low)
        if site_url:
            return site_url, False
        if fallback_default and default_cdp_url:
            return default_cdp_url, True
        return None, False

    def _resolve_vm_target() -> tuple[str | None, str | None]:
        if vm_url or vm_name:
            eff_vm_url, eff_vm_name = vm_url, vm_name
        else:
            if default_vm_url and default_vm_name:
                raise ValueError(
                    "Both FASTCUA_VM_URL and FASTCUA_VM_NAME are set; configure only one VM target."
                )
            eff_vm_url, eff_vm_name = default_vm_url, default_vm_name
        if not eff_vm_url and not eff_vm_name:
            raise ValueError(
                "VM backend requires --vm-url/--vm-name or FASTCUA_VM_URL/FASTCUA_VM_NAME; "
                "refusing to execute on the local machine."
            )
        return eff_vm_url, eff_vm_name

    # 1. Explicit --backend (not "auto"): validate compatibility with all other flags
    if explicit_be is not None and explicit_be != "auto":
        if explicit_be == "desktop" and (has_vm_flags or has_cdp_flags or has_pid_flags):
            raise ValueError(f"Conflicting options with --backend desktop: {', '.join(active_families)}")
        if explicit_be == "cdp" and (has_desktop_scope or has_vm_flags or has_pid_flags):
            raise ValueError(f"Conflicting options with --backend cdp: {', '.join(active_families)}")
        if explicit_be == "pid" and (has_desktop_scope or has_vm_flags or has_cdp_flags):
            raise ValueError(f"Conflicting options with --backend pid: {', '.join(active_families)}")
        if explicit_be == "vm" and (has_desktop_scope or has_cdp_flags or has_pid_flags):
            raise ValueError(f"Conflicting options with --backend vm: {', '.join(active_families)}")
        eff_vm_url, eff_vm_name = _resolve_vm_target() if explicit_be == "vm" else (None, None)
        if explicit_be == "cdp":
            eff_url, eff_url_is_default = _infer_cdp_url()
        else:
            eff_url, eff_url_is_default = url, False
        eff_app = app or (_match_app_in_task(non_url_low, installed_apps=installed_apps) if explicit_be == "pid" else None)
        return BackendChoice(
            backend=explicit_be,
            url=eff_url,
            app=eff_app,
            vm_url=eff_vm_url,
            vm_name=eff_vm_name,
            reason="explicit --backend",
            auto=False,
            url_from_default=eff_url_is_default,
        )

    # 2. Explicit VM execution intent in task (outside URLs) MUST be enforced before local flags or default_backend!
    has_vm_intent = _has_vm_execution_intent(non_url_low)
    if has_vm_intent:
        if has_desktop_scope or has_pid_flags or has_cdp_flags:
            raise ValueError(
                f"Task explicitly requests execution inside a VM/sandbox, which conflicts with {', '.join(active_families)}; "
                "refusing to execute on the local machine."
            )
        eff_vm_url, eff_vm_name = _resolve_vm_target()
        return BackendChoice(
            "vm",
            vm_url=eff_vm_url,
            vm_name=eff_vm_name,
            reason="explicit VM option" if has_vm_flags else "VM task intent",
            auto=not has_vm_flags,
        )

    # 3. Explicit per-call target/flag hints ALWAYS override config default_backend
    if has_desktop_scope:
        return BackendChoice("desktop", reason="explicit --region/--full desktop scope", auto=True)
    if has_vm_flags:
        eff_vm_url, eff_vm_name = _resolve_vm_target()
        return BackendChoice("vm", vm_url=eff_vm_url, vm_name=eff_vm_name, reason="explicit VM option", auto=False)
    if has_cdp_flags:
        reason = f"browser app {app!r}" if app_is_browser else "explicit CDP/headless/URL option"
        eff_url, eff_url_is_default = _infer_cdp_url()
        return BackendChoice("cdp", url=eff_url, reason=reason, auto=False, url_from_default=eff_url_is_default)
    if has_pid_flags:
        eff_app = app or _match_app_in_task(non_url_low, installed_apps=installed_apps)
        if not eff_app:
            raise ValueError(
                "--virtual-display requires --app <AppName> or an identifiable macOS app in the task; "
                "refusing to fall back to local desktop."
            )
        reason = f"explicit app {eff_app!r}" if app else f"--virtual-display with detected app {eff_app!r}"
        return BackendChoice("pid", app=eff_app, reason=reason, auto=False)

    # 4. Config default_backend when caller omitted --backend and passed no target flags
    if explicit_be is None and default_be != "auto":
        eff_vm_url, eff_vm_name = _resolve_vm_target() if default_be == "vm" else (None, None)
        if default_be == "cdp":
            eff_url, eff_url_is_default = _infer_cdp_url()
        else:
            eff_url, eff_url_is_default = None, False
        return BackendChoice(
            backend=default_be,
            url=eff_url,
            app=_match_app_in_task(non_url_low, installed_apps=installed_apps) if default_be == "pid" else None,
            vm_url=eff_vm_url,
            vm_name=eff_vm_name,
            reason=f"config default_backend={default_be}",
            auto=False,
            url_from_default=eff_url_is_default,
        )

    # 5. Native macOS app (outside URLs) with content/execution verbs (e.g. "在备忘录粘贴 URL" or "在终端运行 build.sh")
    has_explicit_browser_word = (
        any(w in non_url_low for w in ("浏览器", "网页", "网站", "browser", "website", "webpage", "chrome"))
        or bool(_BROWSER_SEARCH_RE.search(non_url_low))
    )
    matched_app = _match_app_in_task(non_url_low, installed_apps=installed_apps)
    if matched_app and not has_explicit_browser_word:
        if _CONTENT_VERB_RE.search(non_url_low) and not _BROWSE_VERB_RE.search(non_url_low):
            return BackendChoice("pid", app=matched_app, reason=f"detected app {matched_app!r} (content/command task)", auto=True)

    # 6. Direct URL or valid domain in task -> isolated background browser (CDP)
    if extracted_url:
        return BackendChoice("cdp", url=extracted_url, reason="URL/domain in task", auto=True)

    # 7. Native macOS app mentioned in task (unless explicitly framed as a browser search)
    if matched_app and not has_explicit_browser_word:
        return BackendChoice("pid", app=matched_app, reason=f"detected app {matched_app!r}", auto=True)

    # 8. Known site keywords -> isolated background browser (CDP) with default entry URL
    site_url, site_kw = _match_site_entry_url(t_low)
    if site_url and site_kw:
        return BackendChoice("cdp", url=site_url, reason=f"site intent ({site_kw})", auto=True)

    # 9. Generic web keywords -> isolated background browser (CDP) with configurable default entry URL
    for kw in _GENERIC_WEB_KEYWORDS:
        matched = (
            bool(re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", non_url_low))
            if kw.isascii()
            else (kw in non_url_low)
        )
        if matched:
            return BackendChoice("cdp", url=default_cdp_url, reason=f"web intent ({kw})", auto=True, url_from_default=bool(default_cdp_url))

    # 10. Default fallback: current desktop window
    return BackendChoice("desktop", reason="general screen task", auto=True)


@dataclass
class RealtimeTurnMetrics:
    turn: int
    capture_ms: float = 0.0
    encode_ms: float = 0.0
    ttft_ms: float = 0.0
    decode_ms: float = 0.0
    act_ms: float = 0.0
    total_ms: float = 0.0
    changed: bool = True
    actions: list[str] = field(default_factory=list)
    raw: str = ""


@dataclass
class RealtimeResult:
    ok: bool
    turns: int
    elapsed_s: float
    summary: str = ""
    metrics: list[RealtimeTurnMetrics] = field(default_factory=list)


@dataclass
class _TurnImage:
    """Holds the full-res wire part and a background-computed low-res AOT compacted part."""
    full_part: dict
    compact_future: Future[dict] | None = None
    compact_part: dict | None = None

    def get_compact(self) -> dict:
        if self.compact_part is not None:
            return self.compact_part
        if self.compact_future is not None:
            try:
                self.compact_part = self.compact_future.result(timeout=0.5)
                return self.compact_part
            except Exception:
                pass
        return self.full_part


class RealtimeContext:
    """Multi-turn message history with Ahead-of-Time (AOT) low-res frame compaction.

    - Latest `full_turns` user turns keep full `realtime_max_side` images.
    - Next `history_turns` older turns automatically swap to pre-compacted `realtime_history_side`
      thumbnails (computed in background while GPU/network is busy -> ~0 ms stall).
    - Even older turns omit image payloads completely.
    """

    def __init__(
        self,
        task: str,
        *,
        coord_mode: str = "rel1000",
        full_turns: int = 2,
        history_turns: int = 2,
        history_side: int = 320,
        pool: ThreadPoolExecutor | None = None,
        allow_goto: bool = False,
    ) -> None:
        self.task = task
        self.full_turns = max(1, int(full_turns))
        self.history_turns = max(0, int(history_turns))
        self.history_side = max(96, int(history_side))
        self._pool = pool
        self._sys_msg = {"role": "system", "content": build_ril_system_prompt(coord_mode, allow_goto=allow_goto)}
        self._task_msg = {"role": "user", "content": f"TASK: {task}\nAct immediately on each frame."}
        self._ready_msg = {"role": "assistant", "content": "«noop!»"}
        # Each entry: (text_meta, _TurnImage, assistant_reply_or_None)
        self._turns: list[tuple[str, _TurnImage, str | None]] = []

    def _schedule_compact(self, frame: Frame) -> Future[dict] | None:
        if self.history_turns <= 0 or self._pool is None:
            return None

        def _make_lowres(fr: Frame = frame, side: int = self.history_side) -> dict:
            low = fr.resized(side)
            return vlm.image_part(low, quality=60)

        return self._pool.submit(_make_lowres)

    def add_user_frame(self, frame: Frame, full_part: dict, meta_text: str) -> None:
        ti = _TurnImage(full_part=full_part, compact_future=self._schedule_compact(frame))
        self._turns.append((meta_text, ti, None))

    def set_assistant_reply(self, reply: str) -> None:
        if not self._turns:
            return
        meta, ti, _ = self._turns[-1]
        self._turns[-1] = (meta, ti, reply)

    def build_messages(self) -> list[dict]:
        msgs: list[dict] = [self._sys_msg, self._task_msg, self._ready_msg]
        n = len(self._turns)
        full_start = max(0, n - self.full_turns)
        hist_start = max(0, full_start - self.history_turns)

        for idx, (meta, ti, reply) in enumerate(self._turns):
            if idx >= full_start:
                content: list[dict] | str = [ti.full_part, {"type": "text", "text": meta}]
            elif idx >= hist_start:
                content = [ti.get_compact(), {"type": "text", "text": meta}]
            else:
                content = f"[earlier frame omitted] {meta}"
            msgs.append({"role": "user", "content": content})
            if reply is not None:
                msgs.append({"role": "assistant", "content": reply})
        return msgs


def _is_dangerous_hotkey(keys: tuple[str, ...]) -> bool:
    s = {k.lower() for k in keys}
    if "cmd" in s or "command" in s:
        if "q" in s and len(s) == 2:
            return True
        if ("backspace" in s or "delete" in s) and ("shift" in s):
            return True  # Empty Trash
    return False


def _fast_resize(frame: Frame, max_side: int) -> Frame:
    """Fast INTER_LINEAR downscale (~4x faster than INTER_AREA on Retina frames) preserving coordinate mapping."""
    h, w = frame.image.shape[:2]
    s = max(h, w)
    if s <= max_side:
        return frame
    import cv2
    f = max_side / s
    nw, nh = max(1, int(round(w * f))), max(1, int(round(h * f)))
    img = cv2.resize(frame.image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return Frame(img, frame.origin_x, frame.origin_y, frame.px_per_pt * (nw / w), frame.ts, frame.scale_y * (nh / h))


class RealtimeEngine:
    """Zero-AX / Zero-OCR streaming pure-vision Computer Use engine."""

    def __init__(
        self,
        cfg: Config,
        *,
        inp: Input | None = None,
        safety: Safety | None = None,
        stream_fn: Callable[[list[dict]], Iterator[str]] | None = None,
        capture_fn: Callable[[], tuple[Frame, dict]] | None = None,
        navigate_fn: Callable[[str], None] | None = None,
        preview=None,
        backend_name: str = "desktop",
        background_mode: bool = False,
        takeover_gate=None,
        verbose: bool = True,
    ) -> None:
        self.cfg = cfg
        self.safety = safety or Safety(cfg.failsafe_corner, cfg.pause_on_user_input, cfg.confirm_dangerous)
        self.input = inp or Input(cfg.realtime_click_hold_ms, on_inject=self.safety.note_inject)
        self._stream_fn = stream_fn
        self._capture_fn = capture_fn
        self._navigate_fn = navigate_fn
        self._preview = preview
        self.backend_name = backend_name
        self.background_mode = background_mode
        self._takeover_gate = takeover_gate
        self._last_cursor_norm: tuple[float, float] | None = None
        self._last_clicked: bool = False
        self.verbose = verbose

    def _say(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def _grab_frame(self, *, region: Rect | None, full: bool) -> tuple[Frame, dict]:
        if self._capture_fn is not None:
            return self._capture_fn()
        if region is not None:
            return capture(region), {"region": region}
        if full:
            return capture(), {"full": True}
        return capture_active_window()

    def _wait_brief_change(
        self,
        baseline: np.ndarray | None,
        region: Rect | None,
        max_wait_ms: float,
    ) -> bool:
        if baseline is None or max_wait_ms <= 0:
            return True
        if self._capture_fn is None and region is None:
            return True
        deadline = time.monotonic() + max_wait_ms / 1000.0
        while time.monotonic() < deadline:
            try:
                if self._capture_fn is not None:
                    fr, _ = self._capture_fn()
                    cur_t = thumb(fr)
                else:
                    cur_t, _, _ = capture_fast_thumb(region)
                if diff(baseline, cur_t) > self.cfg.diff_threshold:
                    return True
            except (ScreenLockedError, Aborted):
                raise
            except Exception:
                break
            time.sleep(0.008)
        return False

    def _stream_type_delta(self, text: str) -> None:
        """Type streamed text live, routing newlines/tabs to real Return/Tab key events for macOS app compatibility."""
        if not text:
            return
        buf: list[str] = []
        for ch in text:
            if ch == "\n":
                if buf:
                    self.input.type_unicode("".join(buf), chunk=4)
                    buf.clear()
                self.input.hotkey("return")
            elif ch == "\t":
                if buf:
                    self.input.type_unicode("".join(buf), chunk=4)
                    buf.clear()
                self.input.hotkey("tab")
            elif ch != "\r":
                buf.append(ch)
        if buf:
            self.input.type_unicode("".join(buf), chunk=4)

    @staticmethod
    def _norm_cursor(sx: float, sy: float, frame: Frame) -> tuple[float, float]:
        sr = frame.screen_rect
        rx = (sx - sr.x) / max(1.0, sr.w)
        ry = (sy - sr.y) / max(1.0, sr.h)
        return max(0.0, min(1.0, rx)), max(0.0, min(1.0, ry))

    def _push_preview(
        self,
        frame: Frame,
        *,
        status: str,
        turn: int,
        latency_ms: float = 0.0,
        clicked: bool = False,
    ) -> None:
        if self._preview is None:
            return
        try:
            jpg = None
            if not getattr(self._preview, "streaming", False):
                jpg = _fast_resize(frame, 480).encode_jpeg(65)
            self._preview.update(
                jpg,
                cursor=self._last_cursor_norm,
                click=clicked,
                status=status,
                turn=turn,
                latency_ms=latency_ms,
                backend=self.backend_name,
                paused=None,
            )
        except Exception:
            pass

    def _dispatch_action(self, act: RILAction, frame: Frame) -> tuple[bool, str]:
        """Execute a parsed RILAction directly via the configured Input backend."""
        cm = self.cfg.realtime_coord_mode
        op = act.op
        if op == "invalid":
            return False, f"invalid RIL command: {act.text or act.raw}"
        if op in ("noop", "done", "fail"):
            return True, op

        self.safety.check()

        if op in ("click", "dclick", "tclick", "rclick", "move"):
            pt = to_screen_xy(act.coords[0], act.coords[1], frame, cm)
            if pt is None:
                return False, f"coords out of bounds: {act.coords}"
            sx, sy = pt
            self._last_cursor_norm = self._norm_cursor(sx, sy, frame)
            if op == "move":
                self._last_clicked = False
                self.input.move(sx, sy)
                return True, "move"
            self._last_clicked = True
            count = {"dclick": 2, "tclick": 3}.get(op, 1)
            btn = "right" if op == "rclick" else "left"
            self.input.click(sx, sy, btn, count)
            return True, op

        if op == "drag":
            p1 = to_screen_xy(act.coords[0], act.coords[1], frame, cm)
            p2 = to_screen_xy(act.coords[2], act.coords[3], frame, cm)
            if p1 is None or p2 is None:
                return False, f"drag coords out of bounds: {act.coords}"
            self._last_cursor_norm = self._norm_cursor(p2[0], p2[1], frame)
            self._last_clicked = True
            self.input.drag(p1[0], p1[1], p2[0], p2[1], duration_ms=act.duration or 140.0)
            return True, "drag"

        if op == "type":
            if act.streamed:
                return True, "type-streamed"
            if act.text:
                self.input.type_text(act.text, self.cfg.paste_threshold_chars)
            return True, "type"

        if op == "key":
            if _is_dangerous_hotkey(act.keys):
                if not self.safety.approve(act.describe(), True):
                    return False, "rejected dangerous hotkey"
            self.input.hotkey(*act.keys)
            return True, "key"

        if op == "scroll":
            dy, dx = act.scroll
            if len(act.coords) >= 2:
                pt = to_screen_xy(act.coords[0], act.coords[1], frame, cm)
                if pt is None:
                    return False, f"scroll coords out of bounds: {act.coords}"
                sx, sy = pt
            else:
                sx, sy = frame.screen_rect.center
            self._last_cursor_norm = self._norm_cursor(sx, sy, frame)
            self._last_clicked = False
            self.input.scroll(sx, sy, dy=dy, dx=dx)
            return True, "scroll"

        if op == "wait":
            if act.duration > 0:
                time.sleep(act.duration)
            return True, "wait"

        if op == "goto":
            if self._navigate_fn is None:
                return False, "goto is only supported on CDP browser backend"
            target_url = (act.text or "").strip()
            from urllib.parse import urlsplit
            sp = urlsplit(target_url)
            if sp.scheme.lower() not in ("http", "https") or not sp.netloc:
                return False, f"invalid goto URL: {target_url!r}"
            self._navigate_fn(target_url)
            return True, "goto"

        return False, f"unknown op {op}"

    def run(
        self,
        task: str,
        *,
        region: Rect | None = None,
        full: bool = False,
        max_turns: int | None = None,
        wait_change_ms: float | None = None,
    ) -> RealtimeResult:
        if self._stream_fn is None and not self.cfg.planner.enabled:
            raise RuntimeError("Planner model not configured: set FASTCUA_PLANNER_MODEL (+ BASE_URL / API_KEY)")

        if self._capture_fn is None and self.cfg.use_native and self.cfg.use_sck:
            try:
                start_sck(60)
            except Exception:
                pass

        log = RunLog(self.cfg.runs_dir, f"[realtime] {task}", self.cfg.save_screenshots)
        hk = self.safety.start_hotkey()
        bg_note = "background (user mouse free)" if self.background_mode else "failsafe=top-left"
        self._say(
            f"⚡ realtime [{self.backend_name}]: {task}\n"
            f"  mode=pure-vision RIL ({self.cfg.realtime_coord_mode}, max_side={self.cfg.realtime_max_side}, q={self.cfg.realtime_jpeg_quality}) | "
            f"safety: {bg_note}, kill={'ctrl+alt+cmd+k' if hk else 'n/a'}, Ctrl-C"
        )

        turns_limit = max_turns if max_turns is not None else self.cfg.realtime_max_turns
        wait_ms = wait_change_ms if wait_change_ms is not None else self.cfg.realtime_wait_change_ms
        min_interval_s = self.cfg.realtime_min_interval_ms / 1000.0

        t_start = time.monotonic()
        last_action_ts: float | None = None
        last_actions_str = "none"
        prev_thumb: np.ndarray | None = None
        consecutive_empty = 0
        metrics_list: list[RealtimeTurnMetrics] = []
        ok = False
        summary = ""

        # Temporarily apply faster click_hold_ms and background-mode safety settings
        orig_hold = self.input.hold
        has_pause = hasattr(self.safety, "pause_on_user_input")
        has_failsafe = hasattr(self.safety, "failsafe_corner")
        orig_pause = getattr(self.safety, "pause_on_user_input", False)
        orig_failsafe = getattr(self.safety, "failsafe_corner", False)
        self.input.hold = self.cfg.realtime_click_hold_ms / 1000.0
        if self.background_mode:
            if has_pause:
                self.safety.pause_on_user_input = False
            if has_failsafe:
                self.safety.failsafe_corner = False

        pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="fc-rt")
        ctx = RealtimeContext(
            task,
            coord_mode=self.cfg.realtime_coord_mode,
            full_turns=self.cfg.realtime_vision_turns,
            history_turns=self.cfg.realtime_history_turns,
            history_side=self.cfg.realtime_history_side,
            pool=pool,
            allow_goto=(self._navigate_fn is not None),
        )

        try:
            for turn_idx in range(1, turns_limit + 1):
                self.safety.check()
                took_over = False
                if self._takeover_gate is not None:
                    if getattr(self._takeover_gate, "paused", False):
                        self._takeover_gate.wait_until_resumed()
                    took_over = bool(self._takeover_gate.consume_resumed())
                turn_rev = int(getattr(self._takeover_gate, "rev", 0)) if self._takeover_gate is not None else 0

                def _takeover_invalidated() -> bool:
                    if self._takeover_gate is None:
                        return False
                    if getattr(self._takeover_gate, "paused", False):
                        return True
                    return int(getattr(self._takeover_gate, "rev", 0)) != turn_rev

                t_turn = time.monotonic()

                # 1. Capture frame (zero AX / zero OCR)
                t_cap = time.monotonic()
                frame, info = self._grab_frame(region=region, full=full)
                capture_ms = (time.monotonic() - t_cap) * 1000.0

                cur_thumb = thumb(frame)
                if took_over:
                    prev_thumb = cur_thumb
                    changed = True
                    last_actions_str = "USER_TAKEOVER(re-inspect screen and decide next step)"
                else:
                    changed = True if prev_thumb is None else (diff(prev_thumb, cur_thumb) > self.cfg.diff_threshold)
                    prev_thumb = cur_thumb

                # 2. Fast resize & encode JPEG
                t_enc = time.monotonic()
                wire_frame = _fast_resize(frame, self.cfg.realtime_max_side)
                img_part = vlm.image_part(wire_frame, quality=self.cfg.realtime_jpeg_quality)
                encode_ms = (time.monotonic() - t_enc) * 1000.0
                self._last_clicked = False
                self._push_preview(wire_frame, status="thinking...", turn=turn_idx, latency_ms=capture_ms + encode_ms)

                dt_ms = 0 if last_action_ts is None else int(round((time.monotonic() - last_action_ts) * 1000.0))
                meta = f"turn={turn_idx} dt={dt_ms}ms changed={'yes' if changed else 'no'} last={last_actions_str}"
                if took_over:
                    meta += " user_takeover=yes"
                ctx.add_user_frame(wire_frame, img_part, meta)
                wire_msgs = ctx.build_messages()

                # 3. Stream VLM deltas & execute RIL actions live
                parser = RILStreamParser()
                raw_chunks: list[str] = []
                turn_actions: list[str] = []
                ttft_ms = 0.0
                act_ms_total = 0.0
                saw_first_token = False
                done_flag = False
                fail_flag = False
                batch_aborted = False
                takeover_aborted = False
                had_mutating_action = False
                t_req = time.monotonic()

                stream = (
                    self._stream_fn(wire_msgs)
                    if self._stream_fn is not None
                    else vlm.chat_stream(
                        self.cfg.planner,
                        wire_msgs,
                        max_tokens=self.cfg.realtime_max_tokens,
                        temperature=0.0,
                    )
                )

                def _run_events(ev_list: list) -> None:
                    nonlocal act_ms_total, done_flag, fail_flag, batch_aborted, takeover_aborted, had_mutating_action, summary
                    for ev in ev_list:
                        if done_flag or fail_flag or batch_aborted:
                            break
                        if _takeover_invalidated():
                            batch_aborted = True
                            takeover_aborted = True
                            summary = "aborted stale plan after user takeover"
                            break
                        if isinstance(ev, RILTypeDelta):
                            t_a = time.monotonic()
                            self.safety.check()
                            self._stream_type_delta(ev.text)
                            if getattr(self._preview, "streaming", False):
                                self._preview.update()
                            act_ms_total += (time.monotonic() - t_a) * 1000.0
                            had_mutating_action = True
                        elif isinstance(ev, RILAction):
                            t_a = time.monotonic()
                            ok_act, detail = self._dispatch_action(ev, wire_frame)
                            if ok_act and getattr(self._preview, "streaming", False):
                                self._preview.update(cursor=self._last_cursor_norm, click=self._last_clicked)
                            act_ms_total += (time.monotonic() - t_a) * 1000.0
                            if not ok_act and ev.op == "invalid" and ev.streamed:
                                had_mutating_action = True
                                turn_actions.append(f"{ev.describe()}!ERR({detail};partial_streamed)")
                            else:
                                turn_actions.append(ev.describe() if ok_act else f"{ev.describe()}!ERR({detail})")
                            if ev.op not in ("noop", "done", "fail", "wait", "invalid"):
                                had_mutating_action = True
                            if not ok_act:
                                batch_aborted = True
                                summary = detail
                                break
                            if ev.op == "done":
                                done_flag = True
                                summary = ev.text or "done"
                                break
                            elif ev.op == "fail":
                                fail_flag = True
                                summary = ev.text or "failed"
                                break

                for delta in stream:
                    if _takeover_invalidated():
                        batch_aborted = True
                        takeover_aborted = True
                        summary = "aborted stale plan after user takeover"
                        close_fn = getattr(stream, "close", None)
                        if callable(close_fn):
                            try:
                                close_fn()
                            except Exception:
                                pass
                        break
                    if not saw_first_token:
                        ttft_ms = (time.monotonic() - t_req) * 1000.0
                        saw_first_token = True
                    raw_chunks.append(delta)
                    _run_events(parser.feed(delta))
                    if done_flag or fail_flag or batch_aborted:
                        close_fn = getattr(stream, "close", None)
                        if callable(close_fn):
                            try:
                                close_fn()
                            except Exception:
                                pass
                        break

                # Flush any trailing unterminated command at end of stream (skip if already terminated/aborted)
                if not (done_flag or fail_flag or batch_aborted):
                    _run_events(parser.finish())

                decode_ms = max(0.0, (time.monotonic() - t_req) * 1000.0 - ttft_ms)
                raw_reply = "".join(raw_chunks).strip()
                ctx.set_assistant_reply(raw_reply or "«noop!»")
                if had_mutating_action:
                    last_action_ts = time.monotonic()
                if takeover_aborted:
                    last_actions_str = "USER_TAKEOVER_PAUSED"
                    consecutive_empty = 0
                else:
                    last_actions_str = " ".join(turn_actions) if turn_actions else "noop"
                    if not raw_reply and not turn_actions:
                        consecutive_empty += 1
                    else:
                        consecutive_empty = 0

                total_ms = (time.monotonic() - t_turn) * 1000.0
                m = RealtimeTurnMetrics(
                    turn=turn_idx,
                    capture_ms=capture_ms,
                    encode_ms=encode_ms,
                    ttft_ms=ttft_ms,
                    decode_ms=decode_ms,
                    act_ms=act_ms_total,
                    total_ms=total_ms,
                    changed=changed,
                    actions=turn_actions,
                    raw=raw_reply,
                )
                metrics_list.append(m)
                self._push_preview(
                    wire_frame,
                    status=last_actions_str,
                    turn=turn_idx,
                    latency_ms=total_ms,
                    clicked=self._last_clicked,
                )
                if done_flag and had_mutating_action and getattr(self._preview, "streaming", False):
                    self._preview.wait_for_frame()
                self._say(
                    f"  ⚡ #{turn_idx:02d} {last_actions_str:<36} "
                    f"(cap {capture_ms:.0f}, enc {encode_ms:.0f}, ttft {ttft_ms:.0f}, dec {decode_ms:.0f}, act {act_ms_total:.0f}, tot {total_ms:.0f} ms)"
                )
                log.log({
                    "event": "realtime_turn",
                    "turn": turn_idx,
                    "changed": changed,
                    "actions": turn_actions,
                    "raw": raw_reply,
                    "timings": {
                        "capture_ms": capture_ms,
                        "encode_ms": encode_ms,
                        "ttft_ms": ttft_ms,
                        "decode_ms": decode_ms,
                        "act_ms": act_ms_total,
                        "total_ms": total_ms,
                    },
                    "shot": log.shot(wire_frame, f"rt_{turn_idx}"),
                })

                if done_flag:
                    ok = True
                    break
                if fail_flag:
                    ok = False
                    break
                if consecutive_empty >= 5:
                    summary = "stopped after 5 consecutive empty model replies"
                    ok = False
                    break

                # Optional brief change-wait (useful for slower apps; 0 ms for Aim Trainer / games)
                if had_mutating_action and wait_ms > 0:
                    target_rect = region or info.get("window_rect") or (virtual_screen() if full else frame.screen_rect)
                    self._wait_brief_change(prev_thumb, target_rect, wait_ms)

                if min_interval_s > 0:
                    rem = min_interval_s - (time.monotonic() - t_turn)
                    if rem > 0:
                        time.sleep(rem)
        except (Aborted, ScreenLockedError) as e:
            self._say(f"■ aborted: {e}")
            summary = str(e)
            ok = False
        except KeyboardInterrupt:
            self._say("■ interrupted")
            summary = "interrupted"
            ok = False
        finally:
            self.input.hold = orig_hold
            if has_pause:
                self.safety.pause_on_user_input = orig_pause
            if has_failsafe:
                self.safety.failsafe_corner = orig_failsafe
            pool.shutdown(wait=False, cancel_futures=True)
            dt_all = time.monotonic() - t_start
            self._say(f"{'✔ done' if ok else '✘ stopped'} in {dt_all:.2f}s ({len(metrics_list)} turns) — log: {log.dir}")
            log.log({"event": "result", "success": ok, "seconds": dt_all, "turns": len(metrics_list), "summary": summary})
            log.close()
            self.safety.stop()

        return RealtimeResult(ok=ok, turns=len(metrics_list), elapsed_s=time.monotonic() - t_start, summary=summary, metrics=metrics_list)
