"""Built-in macOS Computer Use benchmark suite & evaluation harness."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from . import scripting


@dataclass(frozen=True)
class BenchTask:
    id: str
    category: str       # system | app_script | browser | gui
    task: str
    expect_tier: str    # S0 | L2
    description: str


BUILTIN_TASKS: tuple[BenchTask, ...] = (
    BenchTask("sys_vol_30", "system", "把音量调到 30%", "S0", "Set macOS output volume via AppleScript"),
    BenchTask("sys_dark_toggle", "system", "切换深色模式", "S0", "Toggle macOS appearance dark mode"),
    BenchTask("sys_clip_read", "system", "读取剪贴板", "S0", "Read macOS pasteboard via pbpaste"),
    BenchTask("sys_clip_write", "system", "把 fastcua_bench 复制到剪贴板", "S0", "Write pasteboard via pbcopy"),
    BenchTask("sys_notify", "system", "发送通知: fastcua 评测运行中", "S0", "Display macOS notification"),
    BenchTask("sys_find_file", "system", "查找名为 fastcua 的文件", "S0", "Spotlight mdfind search"),
    BenchTask("browser_open_url", "browser", "用 Safari 打开 https://example.com", "S0", "Open URL in Safari"),
    BenchTask("browser_cur_tab", "browser", "获取 Safari 当前网址", "S0", "Read active Safari tab URL & title"),
    BenchTask("app_notes_new", "app_script", "在备忘录新建笔记: fastcua 评测测试", "S0", "Create note in Apple Notes via AppleScript"),
    BenchTask("app_calendar_today", "app_script", "查看今天的日程", "S0", "Query today's events in Calendar"),
    BenchTask("gui_safari_search", "gui", "打开 https://example.com 然后点击 More information", "L2", "Compound URL + GUI click task"),
    BenchTask("gui_settings_nav", "gui", "打开系统设置并点击通用", "L2", "Multi-step macOS GUI navigation"),
)


@dataclass
class BenchResult:
    id: str
    category: str
    task: str
    expect_tier: str
    actual_tier: str
    ok: bool
    elapsed_ms: float
    detail: str = ""


def run_benchmark(
    agent=None,
    tasks: tuple[BenchTask, ...] | list[BenchTask] = BUILTIN_TASKS,
    *,
    dry_run: bool = True,
    categories: set[str] | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Run (or dry-run route-check) the macOS benchmark suite and summarize metrics."""
    selected = [t for t in tasks if not categories or t.category in categories]
    results: list[BenchResult] = []
    for bt in selected:
        t0 = time.monotonic()
        route = scripting.route_task(bt.task)
        if dry_run:
            actual_tier = "S0" if route is not None else "L2"
            ok = actual_tier == bt.expect_tier
            detail = route.command if route is not None else "(routed to L2 GUI/planner)"
        else:
            if agent is None:
                raise ValueError("agent is required when dry_run=False")
            actual_tier = "S0" if route is not None else "L2"
            ok = bool(agent.run(bt.task, use_skills=False))
            detail = agent.last_summary or ("ok" if ok else "failed")
        results.append(BenchResult(
            id=bt.id,
            category=bt.category,
            task=bt.task,
            expect_tier=bt.expect_tier,
            actual_tier=actual_tier,
            ok=ok,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
            detail=detail[:160],
        ))

    total = len(results)
    passed = sum(1 for r in results if r.ok)
    s0_count = sum(1 for r in results if r.actual_tier == "S0")
    summary = {
        "mode": "dry_run" if dry_run else "live",
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "s0_routed": s0_count,
        "l2_routed": total - s0_count,
        "avg_ms": round(sum(r.elapsed_ms for r in results) / total, 2) if total else 0.0,
        "results": [asdict(r) for r in results],
    }
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
