"""Single-file HTML visual replay report generator for fastcua run logs (`steps.jsonl` + screenshots)."""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any


def _tier_badge(method: str, step: dict[str, Any]) -> tuple[str, str]:
    m = (method or "").lower()
    reason = str(step.get("reason") or "")
    if reason.startswith("auto-script:") or m in ("applescript", "shell", "cdp"):
        return "S0-SCRIPT", "#0f766e"
    if m.startswith("anchor-") or m == "open-app-noop":
        return "L0-SKILL", "#1d4ed8"
    if m in ("ax-press", "ax-value", "mouse", "drag", "move", "hotkey", "scroll", "open-app", "activate-pid") or m.startswith("type-"):
        return "L1-EXEC", "#6d28d9"
    return "STEP", "#475569"


def _embed_image_data_uri(img_path: Path) -> str:
    if not img_path.is_file():
        return ""
    mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def latest_run_dir(runs_dir: Path) -> Path | None:
    if not runs_dir.is_dir():
        return None
    dirs = sorted((p for p in runs_dir.iterdir() if p.is_dir() and (p / "steps.jsonl").is_file()), reverse=True)
    return dirs[0] if dirs else None


def generate_report(run_dir: Path, out_path: Path | None = None) -> Path:
    """Render a self-contained HTML replay timeline for a fastcua run directory."""
    run_dir = Path(run_dir)
    log_file = run_dir / "steps.jsonl"
    if not log_file.is_file():
        raise FileNotFoundError(f"steps.jsonl not found in {run_dir}")

    events: list[dict[str, Any]] = []
    for line in log_file.read_text("utf-8", "replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    task = ""
    result_ev: dict[str, Any] = {}
    plans: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    rt_turns: list[dict[str, Any]] = []
    for ev in events:
        et = ev.get("event")
        if et == "start":
            task = str(ev.get("task") or "")
        elif et == "result":
            result_ev = ev
        elif et == "plan":
            plans.append(ev)
        elif et == "step":
            steps.append(ev)
        elif et == "realtime_turn":
            rt_turns.append(ev)

    ok_overall = bool(result_ev.get("success", False))
    total_s = float(result_ev.get("seconds") or 0.0)
    passed_steps = sum(1 for s in steps if s.get("ok"))

    cards_html: list[str] = []
    idx = 0
    for ev in events:
        et = ev.get("event")
        if et == "plan":
            thought = html.escape(str(ev.get("thought") or ""))
            status = html.escape(str(ev.get("status") or ""))
            ms = float(ev.get("ms") or 0.0)
            rnd = ev.get("round", "?")
            cards_html.append(
                f'<div class="card plan-card">'
                f'<div class="meta"><span class="badge" style="background:#b45309">L2 PLAN #{rnd}</span>'
                f'<span class="pill">{status}</span><span class="ms">{ms:.0f} ms</span></div>'
                f'<div class="thought">{thought or "(no thought)"}</div></div>'
            )
        elif et == "step":
            idx += 1
            st = ev.get("step") or {}
            ok = bool(ev.get("ok"))
            method = str(ev.get("method") or "-")
            msg = html.escape(str(ev.get("msg") or ""))
            action = html.escape(str(st.get("action") or ""))
            desc_parts = [action]
            for k in ("label", "target", "text"):
                if st.get(k):
                    desc_parts.append(html.escape(str(st[k])[:90]))
            if st.get("keys"):
                desc_parts.append("+".join(html.escape(str(k)) for k in st["keys"]))
            desc = " · ".join(desc_parts)

            badge_lbl, badge_color = _tier_badge(method, st)
            timings = ev.get("timings") or {}
            timing_str = " | ".join(
                f"{k[:-3]}: {float(v):.0f}ms"
                for k, v in timings.items()
                if k.endswith("_ms")
            )
            hit = ev.get("hit") or {}
            hit_str = ""
            if hit:
                hit_str = f"hit=({hit.get('x', 0):.0f},{hit.get('y', 0):.0f}) src={html.escape(str(hit.get('src', '')))} conf={float(hit.get('conf', 0)):.2f}"

            shot_html = ""
            shot_name = ev.get("shot")
            if shot_name:
                uri = _embed_image_data_uri(run_dir / str(shot_name))
                if uri:
                    shot_html = f'<div class="shot-wrap"><img src="{uri}" alt="step {idx}" loading="lazy"/></div>'

            status_cls = "ok" if ok else "fail"
            cards_html.append(
                f'<div class="card step-card {status_cls}">'
                f'<div class="meta">'
                f'<span class="step-num">#{idx}</span>'
                f'<span class="badge" style="background:{badge_color}">{badge_lbl}</span>'
                f'<span class="pill {status_cls}">{"OK" if ok else "FAIL"}</span>'
                f'<span class="method">via {html.escape(method)}</span>'
                f'<span class="ms">{html.escape(timing_str)}</span>'
                f'</div>'
                f'<div class="desc">{desc}</div>'
                f'<div class="sub">{msg}{(" &nbsp;·&nbsp; " + hit_str) if hit_str else ""}</div>'
                f'{shot_html}'
                f'</div>'
            )
        elif et == "realtime_turn":
            turn_num = ev.get("turn", "?")
            acts = ev.get("actions") or []
            acts_str = " ".join(str(a) for a in acts) or "«noop!»"
            has_err = any("!ERR(" in str(a) for a in acts)
            changed = bool(ev.get("changed", True))
            timings = ev.get("timings") or {}
            timing_str = " | ".join(
                f"{k[:-3]}: {float(v):.0f}ms"
                for k, v in timings.items()
                if k.endswith("_ms")
            )
            raw_txt = html.escape(str(ev.get("raw") or ""))[:180]
            shot_html = ""
            shot_name = ev.get("shot")
            if shot_name:
                uri = _embed_image_data_uri(run_dir / str(shot_name))
                if uri:
                    shot_html = f'<div class="shot-wrap"><img src="{uri}" alt="realtime turn {turn_num}" loading="lazy"/></div>'
            status_cls = "fail" if has_err else "ok"
            cards_html.append(
                f'<div class="card step-card {status_cls}">'
                f'<div class="meta">'
                f'<span class="step-num">#{turn_num}</span>'
                f'<span class="badge" style="background:#0284c7">REALTIME-RIL</span>'
                f'<span class="pill {status_cls}">{"ERR" if has_err else "OK"}</span>'
                f'<span class="method">changed={"yes" if changed else "no"}</span>'
                f'<span class="ms">{html.escape(timing_str)}</span>'
                f'</div>'
                f'<div class="desc">{html.escape(acts_str)}</div>'
                f'<div class="sub">raw: {raw_txt or "(empty)"}</div>'
                f'{shot_html}'
                f'</div>'
            )

    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>fastcua Replay — {html.escape(task or run_dir.name)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#0f172a; color:#e2e8f0; margin:0; padding:24px; }}
  .wrap {{ max-width: 980px; margin: 0 auto; }}
  .header {{ background:#1e293b; border:1px solid #334155; border-radius:12px; padding:18px 22px; margin-bottom:20px; }}
  .header h1 {{ margin:0 0 8px 0; font-size:20px; }}
  .stats {{ display:flex; flex-wrap:wrap; gap:14px; font-size:13px; color:#94a3b8; }}
  .stats strong {{ color:#f8fafc; }}
  .card {{ background:#1e293b; border:1px solid #334155; border-radius:10px; padding:14px 16px; margin-bottom:12px; }}
  .step-card.ok {{ border-left:4px solid #22c55e; }}
  .step-card.fail {{ border-left:4px solid #ef4444; }}
  .plan-card {{ border-left:4px solid #f59e0b; background:#1c1917; }}
  .meta {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; font-size:12px; margin-bottom:6px; }}
  .step-num {{ font-weight:700; color:#94a3b8; }}
  .badge {{ color:#fff; padding:2px 8px; border-radius:999px; font-weight:600; font-size:11px; }}
  .pill {{ padding:2px 7px; border-radius:6px; font-weight:600; background:#334155; color:#f1f5f9; }}
  .pill.ok {{ background:#14532d; color:#86efac; }}
  .pill.fail {{ background:#7f1d1d; color:#fca5a5; }}
  .method {{ color:#cbd5e1; }}
  .ms {{ margin-left:auto; color:#94a3b8; font-family:ui-monospace, SFMono-Regular, monospace; }}
  .desc {{ font-size:14px; font-weight:600; color:#f8fafc; margin-bottom:4px; word-break:break-word; }}
  .thought {{ font-size:13px; color:#fde68a; }}
  .sub {{ font-size:12px; color:#94a3b8; font-family:ui-monospace, SFMono-Regular, monospace; word-break:break-all; }}
  .shot-wrap {{ margin-top:10px; }}
  .shot-wrap img {{ max-width:100%; border-radius:8px; border:1px solid #334155; display:block; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <h1>{html.escape(task or run_dir.name)}</h1>
    <div class="stats">
      <span>Status: <strong style="color:{'#4ade80' if ok_overall else '#f87171'}">{'SUCCESS' if ok_overall else 'FAILED'}</strong></span>
      <span>Duration: <strong>{total_s:.2f}s</strong></span>
      <span>Steps: <strong>{passed_steps}/{len(steps)}</strong></span>
      <span>L2 Rounds: <strong>{len(plans)}</strong></span>
      {f'<span>Realtime Turns: <strong>{len(rt_turns)}</strong></span>' if rt_turns else ''}
      <span>Log: <strong>{html.escape(str(run_dir))}</strong></span>
    </div>
  </div>
  {"".join(cards_html) or '<div class="card">No step events recorded.</div>'}
</div>
</body>
</html>
"""
    dest = Path(out_path) if out_path else (run_dir / "report.html")
    dest.write_text(doc, encoding="utf-8")
    return dest
