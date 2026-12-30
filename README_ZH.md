# fastcua 2.0

[English](README.md) | **简体中文** · [MIT License](LICENSE) · Python 3.12+ · macOS

**fastcua** 让 AI 智能体在 macOS 上操作指定窗口、浏览器标签页或虚拟机。你可以在预览小窗里查看进度，随时接管，修改后再让智能体继续。通过 MCP、Python SDK 或命令行接入本地或云端模型。

[![fastcua 2.0 动画演示，选定计算器窗口、手动接管并恢复自动操作](docs/demo.gif)](https://github.com/Coder-Fiora/fastcua/releases/download/v2.0.0/fastcua-2.0.mp4)

[下载 10 秒演示动画（MP4 · 1080p）](https://github.com/Coder-Fiora/fastcua/releases/download/v2.0.0/fastcua-2.0.mp4) · [查看 2.0 更新日志](#更新日志)

```
S0 脚本直达   (~10-80ms, 0截图)  打开 URL、调音量、切深色模式、剪贴板、通知、Finder、mdfind、媒体控制等
L0 技能回放   (~50-150ms 定位)   跑通一次的操作会存下来，下次直接按 AX 签名 → OCR 文字 → 图像模板回放
L1 本地定位   (~20-400ms)        AX 树、macOS Vision OCR、本地小 VLM 并行找目标，带编号标注（SoM）
L2 模型规划   (本地或云端)       标准 Function Calling（不支持时自动退回 JSON），只保留最近几轮截图，卡住会自动重试
RT 纯视觉实时 (~10-25ms 客户端开销) 零 AX/OCR/settle 的流式 RIL 闭环（fastcua live），面向 Canvas、游戏、Aim Trainer 与陌生界面
```

每次操作都会按这个顺序走：**安全检查 → 能用脚本就用脚本，否则定位控件 → 执行（优先接口/快捷键，其次键鼠）→ 等画面稳定 → 校验结果**。

## 安装和授权

```bash
cd fastcua
uv sync
uv run fastcua --version
uv run fastcua doctor --prompt     # 检查权限、屏幕缩放和各步骤耗时
```

需要在「系统设置 → 隐私与安全性」里给**运行命令的终端**（Terminal / iTerm / VS Code）开启以下权限，开完重启终端：
- **屏幕录制**（必需）
- **辅助功能**（必需）
- **输入监控**（可选，用于全局急停快捷键 `ctrl+alt+cmd+k`）
- **自动化**（可选，用于 `osascript` 控制 System Events 或其他应用）

## 怎么接入

### 1. 作为 MCP Server 接入（不用写代码）

`fastcua mcp` 通过 stdio 提供 `fastcua_session`、`fastcua_cdp`、`fastcua_observe`、`fastcua_act`、`fastcua_replay`、`fastcua_locate`、`fastcua_probe`、`fastcua_skills`、`fastcua_run` 这几个工具。截图会直接以图片块返回，同时附上 AX 文本、画面变化和当前应用的脚本提示。Claude Desktop、Cursor、Gemini CLI、OpenCode 或其他支持 MCP 的客户端配好就能用，不用配 `FASTCUA_PLANNER_MODEL`（完整配置见 [`examples/mcp_claude_desktop.json`](examples/mcp_claude_desktop.json)）：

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

### 2. Python SDK 接入

完整示例见 [`examples/openai_agent_loop.py`](examples/openai_agent_loop.py)：

```python
from fastcua import ComputerUseToolkit

kit = ComputerUseToolkit(allow_shell=False)

# 按模型格式导出工具定义
tools_openai    = kit.openai_tools()      # OpenAI / Ollama / vLLM / LM Studio / DeepSeek / Qwen
tools_anthropic = kit.anthropic_tools()   # Claude
tools_gemini    = kit.gemini_tools()      # Gemini

# 执行工具调用并转回对应消息格式（自动带截图）
res = kit.execute("fastcua_observe", {"som": True})
messages.extend(res.to_openai_messages(tool_call_id="call_1"))
```

### 3. 直接用 CLI 跑（`fastcua run`）

接任何兼容 OpenAI 接口的模型都能跑。默认用 Function Calling，服务端不支持 `tools` 时会自动退回 JSON 输出：

```bash
# Ollama / vLLM / DashScope / DeepSeek / OpenRouter 等都可以
export FASTCUA_PLANNER_BASE_URL=http://localhost:11434/v1
export FASTCUA_PLANNER_API_KEY=ollama
export FASTCUA_PLANNER_MODEL=qwen2.5vl:7b

# 可选配置
export FASTCUA_PLANNER_MODE=auto          # auto | tools | json
export FASTCUA_MAX_VISION_TURNS=2         # 上下文里保留最近几轮截图，避免 token 爆炸
export FASTCUA_AUTO_SCRIPT=1              # 默认开启：自动识别可直接跑脚本的任务 + 探测 AppleScript/JXA
export FASTCUA_ALLOW_SHELL=0              # 设为 1 或传 --allow-shell 允许执行 Shell 命令

# 可选：配一个本地小 VLM 辅助定位（不配就只用 AX + OCR + SoM）
export FASTCUA_GROUNDER_BASE_URL=http://localhost:11434/v1
export FASTCUA_GROUNDER_MODEL=qwen2.5vl:3b
export FASTCUA_GROUNDER_COORD_MODE=auto   # 自动识别 ui-tars / qwen2.5-vl / qwen3-vl / seeclick
```

## 常用命令

```bash
# 看当前窗口（--som 给无标签图标编号，--som-all 给所有可点击控件编号，--diff 只看变化）
uv run fastcua observe --som
uv run fastcua observe --som-all --diff

# 看看某个任务能不能直接走脚本，以及某个 App 支持哪些脚本能力
uv run fastcua probe "把音量调到 30%"
uv run fastcua probe --app Safari

# 调试元素定位
uv run fastcua locate "保存" --delay 3 --move

# 执行任务（简单指令直接跑脚本，复杂任务走模型并在成功后存成技能）
uv run fastcua run "开启深色模式"
uv run fastcua run "在备忘录里新建一条笔记，内容是 买牛奶" --delay 2

# 纯视觉高频实时模式（面向 Canvas / 游戏 / Aim Trainer / 陌生界面）
uv run fastcua live "看到蓝色目标立刻点击" --delay 2 --max-turns 40
uv run fastcua live "Play Aim Trainer" --region 200,150,900,650 --max-side 800 --quality 65
uv run fastcua run "在画布上画一个圆" --realtime

# 允许混用 Shell，或者关掉自动脚本
uv run fastcua run "整理桌面上的截屏到 screenshots 文件夹" --allow-shell
uv run fastcua run "开启深色模式" --no-auto-script

# 相同流程换参数会直接命中已保存的技能
uv run fastcua run "在 Safari 搜索 天气预报" -p q=天气预报
uv run fastcua run "在 Safari 搜索 股票行情"

# 通过 CDP 直接操作浏览器（启动 Chrome/Edge/Arc/Brave 时需加 --remote-debugging-port=9222）
uv run fastcua cdp tabs
uv run fastcua cdp dom
uv run fastcua cdp click --text "Sign in"

# 生成 HTML 回放报告 / 跑评测集
uv run fastcua report
uv run fastcua bench

# 管理已保存的技能
uv run fastcua skills list | clear | rm <key>
```

- **自定义脚本规则**：可以在 `~/.fastcua/script_rules.json` 里写正则到 AppleScript/Shell 的映射，命中就不截屏、不调模型（参考 [`examples/custom_script_rules.json`](examples/custom_script_rules.json)）。
- **运行日志**：每次运行保存在 `~/.fastcua/runs/<时间戳>/`，`steps.jsonl` 里有每一步的层级、定位方式和耗时，`fastcua report` 可以直接渲染成网页时间线。
- **跨平台代码**：平台相关实现在 `src/fastcua/backends/`，包含 `MacOSBackend` 和 `WindowsBackend`。

### 实时预览小窗

`session`、MCP、`live` 和 `run --realtime` 的预览独立于模型请求。Chrome 优先推送绑定标签的缩略图，无法推流时仍只抓取该标签。VM 从虚拟机获取 JPEG，PID 模式只采集绑定窗口。静止画面会减少刷新。预览帧不送给模型。

在 macOS 上，预览小窗默认开启，按比例显示完整画面，显示和调整大小时不会抢走当前应用的键盘焦点。将鼠标移入小窗，点「接管操作」可暂停自动化。支持手动接管的后端还会调出目标窗口。点「继续自动」可恢复，点右上角的关闭按钮会停止任务。

fastcua 会跟踪发起预览的 agy 进程，普通终端则跟踪交互式 shell。调用方退出时只关闭预览，后台会话保留。用 `fastcua observe --preview` 重新显示预览，用 `fastcua session stop` 结束会话。

默认目标为 30 FPS。可在启动会话或 MCP 服务之前设置 `FASTCUA_PREVIEW_FPS`（1–30）。实际帧率受网页、设备和网络影响。远程 VM 带宽有限时可尝试 `FASTCUA_PREVIEW_FPS=10`，也可使用 `--no-preview` 关闭小窗。

### 选择应用中的窗口

`fastcua session windows --app Calculator` 只列出已运行应用的普通窗口，不启动应用或切换焦点。先从结果中找到目标的 `window_id`，再把示例中的 123 替换为该编号。

```sh
fastcua session windows --app Calculator
fastcua observe --app Calculator --window-id 123
fastcua session status
```

`session start`、`observe`、`act` 和 `live` 支持 `--app` 加 `--window-id`。MCP 通过 `fastcua_session` 的 `windows` 操作列出窗口，在 start、observe 或 act 时传入 `app` 和整数 `window_id`。不能与虚拟显示器合用。可观察被遮挡的窗口，但只有绑定窗口位于该应用的最前方时才允许发送 PID 输入。窗口关闭后请重新列出并选择。

### 诊断与恢复

`session status` 的 `preview` 表示预览进程是否存活。`preview_stats` 中的 `fps` 是最近一秒发送到小窗的帧数，静止时可为 0。`capture_ms` 是最近一次成功采集耗时，单位为毫秒。`last_error`、`last_exit`、`restarts` 分别记录错误类型、子进程退出码和本次预览的重启次数。顶层另有 PID 的 `window_id`、`capture_ms`、`capture_error` 和会话的 `resume_error`。

预览意外退出后最多自动重启两次，间隔依次为 0.2 秒和 0.8 秒。若状态为 `failed`，可用 `fastcua observe --preview` 重新打开。手动关闭会停止任务，调用方退出只关闭预览。恢复失败后仍保持暂停并监控目标窗口。

常规测试用 `uv run pytest tests`。设置 `FASTCUA_TEST_HUD=1` 可在已登录的 macOS 桌面验证真实小窗，期间保持前台不变。设置 `FASTCUA_STRESS_SECONDS=120` 可运行两分钟的接管与断线测试。

## 安全机制

macOS 上，fastcua 新启动的 Chromium 浏览器使用 `--use-mock-keychain`，避免后台启动时请求登录钥匙串。此设置仅用于自动化专用浏览器，不适合保存密码。新建的常驻浏览器使用 `~/.fastcua/chrome-profile-mock`，旧的 `chrome-profile` 保持原样。首次使用新目录时可能需要重新登录网站。附加到现有浏览器时不改变其启动参数。

详细说明见 [`SECURITY.md`](SECURITY.md)：

- 鼠标甩到**屏幕左上角**：立刻停止
- `ctrl+alt+cmd+k`（需开“输入监控”）或 `Ctrl-C`：停止
- 检测到你在动键鼠：自动暂停，等你停手再继续
- 删除、发送、支付、提交，以及危险的 AppleScript / CDP / Shell 操作默认会弹窗或要求确认（传 `--yes-dangerous` 跳过）；没开 `--allow-shell` 时默认禁止 AppleScript 里的 `do shell script`

## 更新日志

### 2.0.0 · 2026-12-30 · 后台会话与手动接管

- 通过 CLI 或 MCP 连接已有的 macOS 窗口、独立的 Chromium 标签页或虚拟机。用 `session windows --app` 列出窗口，再用 `--window-id` 绑定目标。
- 预览小窗默认开启，显示时保留当前应用的键盘焦点。需要修改操作时，点「接管操作」，完成后点「继续自动」。
- 目标隐藏或最小化时，仅在能确认窗口归属时提供只读辅助功能信息。窗口恢复后需要重新观察才能输入。意外断线时阻止自动切回桌面。
- `fastcua session status` 显示采集耗时、预览帧率和恢复信息。预览进程异常退出后最多重启两次。

### 2026-12-29 — 纯视觉高频实时交互模式（`fastcua live`）
- **极简 RIL 协议与流式执行（`ril.py`、`vlm.py`）**：新增紧凑交互语言 RIL（`«click!x,y»`、`«drag!...»`、`«type!"..."»`、`«key!...»`、`«scroll!...»`、`«noop!»`、`«done!»`），单次点击输出从 ~50–80 token 压缩至 ~6–9 token；新增 SSE 长连接流式推理 `vlm.chat_stream()`，支持边生成边打字（自动将 `\n`/`\t` 路由为真实回车/Tab 按键）。
- **零 AX / 零 OCR 实时引擎（`realtime.py`）**：新增 `RealtimeEngine`（`fastcua live` / `fastcua run --realtime`），采用 60 FPS ScreenCaptureKit 采图、`INTER_LINEAR` 快速缩放、后台线程池 AOT 低清历史帧预压缩（320px）、带 `dt=<ms>ms` 间隔提示的 Behavior Prompting 以及连续空回复熔断保护。
- **回放报告与安全补齐（`report.py`、`cli.py`）**：`fastcua report` 新增 `REALTIME-RIL` 卡片与全链路分段耗时展示（`capture / encode / ttft / decode / act / total`）；补齐 `live` 命令的 daemon 防重复执行守卫与 `--region` 宽高校验。

## 相关项目

| 项目 | 简介 |
| --- | --- |
| [fastcua](https://github.com/Coder-Fiora/fastcua) | macOS 桌面自动化引擎（脚本直达 / 技能回放 / 本地定位 / MCP & SDK） |
| [mcp-gate](https://github.com/Coder-Fiora/mcp-gate) | 自托管 MCP 安全与治理网关（RBAC、人工审批、策略 Dry Run、脱敏、审计回放） |
| [ppt-template-forge](https://github.com/Coder-Fiora/ppt-template-forge) | 原生 OOXML PPT 母版积木库、JSON 填坑引擎、质检器与 MCP Server |
| [agent-trace-viewer](https://github.com/Coder-Fiora/agent-trace-viewer) | 零后端纯前端 Agent 轨迹调试器（瀑布图、定位准星、上下文与双 Trace Diff） |
| [agent-engineering-handbook](https://github.com/Coder-Fiora/agent-engineering-handbook) | 15 章 AI Agent 工程实战手册与 14 个零密钥可运行 Python 示例 |

## 协议

[MIT License](LICENSE)
