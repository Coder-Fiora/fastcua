# fastcua 2.0 — Model-Agnostic Tiered Computer Use Engine (macOS)

**English** | [简体中文](README_ZH.md) · [MIT License](LICENSE) · Python 3.12+ · macOS

**fastcua** lets AI agents work in a specific macOS window, browser tab or virtual machine. Watch the live preview, take over to make an edit, then resume the same session. Connect a local or hosted model through MCP, the Python SDK or the CLI.

[![fastcua 2.0 animation showing window selection, manual takeover and resume in Calculator](docs/demo.gif)](https://github.com/Coder-Fiora/fastcua/releases/download/v2.0.0/fastcua-2.0.mp4)

[Download the 10-second animation (MP4 · 1080p)](https://github.com/Coder-Fiora/fastcua/releases/download/v2.0.0/fastcua-2.0.mp4) · [What's new in 2.0](#changelog)

```
S0 Direct Scripting  (~10-80ms, 0 screenshots)  Deterministic macOS routing: URLs, volume, dark mode, clipboard, notifications, Finder, mdfind, media, Notes/Calendar/Mail
L0 Skill Replay      (~50-150ms grounding)      Multi-anchor compiled trajectories: AX signature -> OCR text -> image template + relative-position check
L1 Local Grounding   (~20-400ms)                Parallel AX tree / Vision OCR / local VLM race + Set-of-Marks (SoM) + AX snapping
L2 Any LLM Planner   (Cloud or Local)           Standard Function Calling (auto JSON fallback) + sliding vision window + app scripting hints + loop self-recovery
RT Pure-Vision Live  (~10-25ms client overhead) Zero-AX/OCR/settle streaming RIL loop (`fastcua live`) for Canvas, games, Aim Trainer & unfamiliar UI
```

Every step follows a deterministic loop: **Safety check -> Script route / Grounding -> Execute (script/AX API > shortcut > mouse/keyboard) -> Frame-diff settle -> Outcome verification**.

## Installation & Permissions

```bash
cd fastcua
uv sync
uv run fastcua --version
uv run fastcua doctor --prompt     # Check permissions, display scaling, and perception latency
```

Grant the following macOS permissions to the **terminal running fastcua** (Terminal, iTerm2, or VS Code), then restart your terminal:
- System Settings -> Privacy & Security -> **Screen Recording**
- System Settings -> Privacy & Security -> **Accessibility**
- *(Optional)* **Input Monitoring**: enables the global emergency kill hotkey `ctrl+alt+cmd+k`
- *(Optional)* **Automation**: allows `osascript` to control System Events and scriptable apps

## Three Model-Agnostic Integration Modes

### 1. Multimodal MCP Server (Zero-Code Integration for Any MCP Host)

`fastcua mcp` exposes `fastcua_session`, `fastcua_cdp`, `fastcua_observe`, `fastcua_act`, `fastcua_replay`, `fastcua_locate`, `fastcua_probe`, `fastcua_skills`, and `fastcua_run` over stdio. Screenshot tools return **inline MCP `image` blocks alongside AX/diff text and live app scripting hints**, so Claude Desktop, Cursor, Gemini CLI, OpenCode, or custom MCP hosts can see and operate the desktop immediately without setting `FASTCUA_PLANNER_MODEL` (see [`examples/mcp_claude_desktop.json`](examples/mcp_claude_desktop.json)):

```json
{
  "mcpServers": {
    "fastcua": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/fastcua", "fastcua", "mcp"]
    }
  }
}
```

### 2. Model-Agnostic Python SDK (Plug Into Any Custom Agent Loop)

See [`examples/openai_agent_loop.py`](examples/openai_agent_loop.py) for a complete runnable loop:

```python
from fastcua import ComputerUseToolkit

kit = ComputerUseToolkit(allow_shell=False)

# Export tool schemas for any provider:
tools_openai    = kit.openai_tools()      # OpenAI / Ollama / vLLM / LM Studio / DeepSeek / Qwen
tools_anthropic = kit.anthropic_tools()   # Claude
tools_gemini    = kit.gemini_tools()      # Any Gemini model (no proprietary CUA API required)

# Execute a tool call and convert directly to provider message blocks (with inline screenshots):
res = kit.execute("fastcua_observe", {"som": True})
messages.extend(res.to_openai_messages(tool_call_id="call_1"))
```

### 3. Standalone Autonomous CLI (`fastcua run` with Any OpenAI-Compatible Endpoint)

The L2 planner defaults to standard **Function Calling** (automatically falling back to JSON mode if a local server does not support `tools`), with a **sliding vision window** (retaining only the latest 2 screenshot turns), **incremental AX diffs**, **automatic app scriptability probing (AppleScript / JXA / CDP)**, and **full-SoM escalation** on repeated failures:

```bash
# Any OpenAI-compatible API works (Ollama, vLLM, DashScope, DeepSeek, OpenRouter, etc.)
export FASTCUA_PLANNER_BASE_URL=http://localhost:11434/v1
export FASTCUA_PLANNER_API_KEY=ollama
export FASTCUA_PLANNER_MODEL=qwen2.5vl:7b

# Optional planner & scripting controls
export FASTCUA_PLANNER_MODE=auto          # auto (tools first, fallback to json) | tools | json
export FASTCUA_MAX_VISION_TURNS=2         # Number of recent screenshot turns kept in context
export FASTCUA_AUTO_SCRIPT=1              # Default on: S0 script routing + app AppleScript/JXA probing
export FASTCUA_ALLOW_SHELL=0              # Set to 1 or pass --allow-shell to allow arbitrary shell commands

# Optional L1 local VLM grounder (omitting it uses AX + Vision OCR + SoM only)
export FASTCUA_GROUNDER_BASE_URL=http://localhost:11434/v1
export FASTCUA_GROUNDER_MODEL=qwen2.5vl:3b
export FASTCUA_GROUNDER_COORD_MODE=auto   # Auto-detects ui-tars / qwen2.5-vl / qwen3-vl / seeclick
```

## Common CLI Commands

```bash
# Inspect the active window (--som labels icon-only buttons, --som-all labels all controls, --diff shows changes)
uv run fastcua observe --som
uv run fastcua observe --som-all --diff

# Check whether a task can be routed directly to S0 or inspect an app's AppleScript/JXA/CDP support
uv run fastcua probe "set volume to 30%"
uv run fastcua probe --app Safari

# Debug L1 grounding
uv run fastcua locate "Save" --delay 3 --move

# Run tasks autonomously (single-intent tasks hit S0; multi-step tasks run L2 and compile to L0 skills)
uv run fastcua run "enable dark mode"
uv run fastcua run "create a note in Notes saying Buy milk" --delay 2

# Pure-vision high-frequency RIL mode (Canvas, games, Aim Trainer, unfamiliar UI)
uv run fastcua live "Click every blue target as soon as it appears" --delay 2 --max-turns 40
uv run fastcua live "Play Aim Trainer" --region 200,150,900,650 --max-side 800 --quality 65
uv run fastcua run "Draw a circle on the canvas" --realtime

# Toggle auto-scripting or enable hybrid GUI + shell execution
uv run fastcua run "organize Desktop screenshots into a screenshots folder" --allow-shell
uv run fastcua run "enable dark mode" --no-auto-script

# Parameterized skill replay (auto parameter extraction & fuzzy matching)
uv run fastcua run "search weather in Safari" -p q=weather
uv run fastcua run "search stock prices in Safari"

# Direct Chromium CDP control (start Chrome/Edge/Arc/Brave with --remote-debugging-port=9222)
uv run fastcua cdp tabs
uv run fastcua cdp dom
uv run fastcua cdp click --text "Sign in"

# Generate a single-page HTML replay report & run built-in benchmarks
uv run fastcua report
uv run fastcua bench

uv run fastcua skills list | clear | rm <key>
```

- **Custom S0 script rules**: Place regex-to-AppleScript/Shell mappings in `~/.fastcua/script_rules.json` for zero-screenshot, zero-token execution (see [`examples/custom_script_rules.json`](examples/custom_script_rules.json)).
- **Run logs & replay**: Every run logs tier routing, grounding sources, and per-step timings to `~/.fastcua/runs/<timestamp>/steps.jsonl`; render an interactive timeline with `fastcua report`.
- **Platform backends**: Backend abstractions live under `src/fastcua/backends/` (`MacOSBackend` + `WindowsBackend` PowerShell/Win32 adapter).

### Live preview

The preview in `session`, MCP, `live` and `run --realtime` runs independently of model requests. Chrome streams thumbnails of the bound tab and falls back to capturing that same tab if streaming is unavailable. VM mode requests JPEGs from the guest. PID mode captures the bound window. Static scenes refresh less often. Preview frames stay out of model requests.

On macOS, the preview opens by default and resizes to fit the full frame without taking keyboard focus. Hover over it and click **接管操作** to pause automation and bring the target window forward where supported. Click **继续自动** to resume. The close button stops the task.

FastCUA tracks the agy process that opened the preview or the interactive shell in a regular terminal. When the caller exits, the preview closes and the background session stays available. Use `fastcua observe --preview` to show it again or `fastcua session stop` to end the session.

Set `FASTCUA_PREVIEW_FPS` before starting a session or MCP server to adjust the target frame rate (1–30, default 30). Actual rates depend on the page, device and network. Try `FASTCUA_PREVIEW_FPS=10` over a slow VM connection or use `--no-preview` to disable the window.

### Select a window

List windows of an already running application. Substitute a returned `window_id` for 123.

```sh
fastcua session windows --app Calculator
fastcua observe --app Calculator --window-id 123
fastcua session status
```

Use `--app` and `--window-id` with `session start`, `observe`, `act` or `live`. In MCP, use the `windows` action of `fastcua_session`, then pass `app` and an integer `window_id` to start, observe or act. Pinning requires a running application and excludes virtual displays. An occluded window can be observed, but PID input requires it to be the front window of that application. List windows again after closing the target.

### Diagnostics and recovery

`session status` reports process liveness in `preview`. Inside `preview_stats`, `fps` counts frames sent to the HUD in the last second (zero is normal for a static image), `capture_ms` measures the last successful capture in milliseconds, and `last_error`, `last_exit` and `restarts` describe recovery. The session also reports PID `window_id`, `capture_ms`, `capture_error` and the last `resume_error`.

Unexpected exits trigger at most two restarts per preview, after 0.2 and 0.8 seconds. Use `fastcua observe --preview` to retry after a failed recovery. A user close stops the task. Owner exit closes only the preview. Failed resume keeps the session paused and monitors target loss.

Run `uv run pytest tests` for routine checks. Set `FASTCUA_TEST_HUD=1` for real windows in an interactive macOS login and keep the foreground application unchanged. Set `FASTCUA_STRESS_SECONDS=120` for a two-minute takeover and disconnect test.

## Safety Brakes & Guardrails

On macOS, fastcua launches isolated Chromium instances with `--use-mock-keychain` to avoid login Keychain prompts. Avoid saving passwords in these automation profiles. Newly launched managed browsers use `~/.fastcua/chrome-profile-mock`, leaving the old `chrome-profile` intact. You may need to sign in again. Attaching to a running browser leaves its launch settings unchanged.

See [`SECURITY.md`](SECURITY.md) for the full threat model and permission boundaries:

- **Top-left corner fail-safe**: Fling the mouse cursor to the top-left corner of the screen to abort immediately.
- **Emergency stop hotkeys**: Press `ctrl+alt+cmd+k` (requires Input Monitoring permission) or `Ctrl-C` in the terminal.
- **Live user activity pause**: Automatically pauses whenever physical mouse or keyboard input is detected, resuming once idle.
- **Dangerous action confirmation**: Destructive GUI actions (delete, send, pay, submit), dangerous AppleScript (emptying Trash, privilege escalation), risky CDP calls (reading cookies/storage, `javascript:` navigation), and dangerous shell commands (`rm -rf`, `sudo`, `curl | sh`) require explicit confirmation (override with `--yes-dangerous`). `do shell script` inside AppleScript is blocked by default unless `--allow-shell` is enabled.

## Changelog

### 2.0.0 · 2026-12-30 · Background sessions and manual takeover

- Use the CLI or MCP to connect to a macOS window, an isolated Chromium tab or a VM. List running windows with `session windows --app` and pin one with `--window-id`.
- Watch a live preview without moving keyboard focus. Take over to make a change, then resume automation in the same session.
- Hidden or minimized windows expose only read-only Accessibility data when ownership can be verified. Observe again after restoring the window to enable input. An unexpected disconnect blocks automatic desktop fallback.
- Check capture latency, preview frame rate and recovery details with `fastcua session status`. The preview retries up to twice after an unexpected exit.

### 2026-12-29 — Pure-Vision High-Frequency Realtime Mode (`fastcua live`)
- **Compact RIL & Live Streaming (`src/fastcua/ril.py`, `src/fastcua/vlm.py`)**: Added Real-time Interaction Language (`«click!x,y»`, `«drag!...»`, `«type!"..."»`, `«key!...»`, `«scroll!...»`, `«noop!»`, `«done!»`) shrinking per-click output from ~50–80 JSON tokens to ~6–9 tokens, paired with persistent keep-alive SSE streaming (`vlm.chat_stream`) and live character-by-character typing (routing `\n`/`\t` to real Return/Tab keys).
- **Zero-AX / Zero-OCR Realtime Engine (`src/fastcua/realtime.py`)**: Added `RealtimeEngine` (`fastcua live` / `fastcua run --realtime`) with 60 FPS ScreenCaptureKit capture, fast `INTER_LINEAR` downscaling, Ahead-of-Time (AOT) background low-res frame compaction (320px history), elapsed `dt=<ms>ms` behavior prompting, and consecutive empty-reply circuit breaker.
- **HTML Report & Safety Integration (`src/fastcua/report.py`, `src/fastcua/cli.py`)**: Added `REALTIME-RIL` timeline cards with per-stage latency breakdown (`capture / encode / ttft / decode / act / total`) to `fastcua report`, daemon side-effect guard for `live`, and `--region` validation.

## Related Projects

| Project | Description |
| --- | --- |
| [fastcua](https://github.com/Coder-Fiora/fastcua) | Model-agnostic tiered macOS Computer Use engine (scripting / skill replay / AX+OCR+VLM / MCP & SDK) |
| [mcp-gate](https://github.com/Coder-Fiora/mcp-gate) | Self-hosted MCP Security & Governance Gateway (RBAC, HITL approvals, policy dry-run, PII redaction, audit replay) |
| [ppt-template-forge](https://github.com/Coder-Fiora/ppt-template-forge) | Native OOXML PowerPoint template library, slot-filling engine, auditor & MCP server |
| [agent-trace-viewer](https://github.com/Coder-Fiora/agent-trace-viewer) | Zero-backend browser debugger for Agent traces, waterfalls, hit-point overlays & Trace Diff |
| [agent-engineering-handbook](https://github.com/Coder-Fiora/agent-engineering-handbook) | 15-chapter AI Agent engineering handbook with 14 zero-API-key runnable Python demos |

## License

Released under the [MIT License](LICENSE).
