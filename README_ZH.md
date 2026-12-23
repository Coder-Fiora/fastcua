# fastcua — 模型无关的分层极速 Computer Use 引擎（macOS）

[English](README.md) | **简体中文** · [MIT License](LICENSE) · Python 3.12+ · macOS

目标：**不绑定任何大厂专有 Computer Use API**，把感知、定位、执行、验证和技能沉淀做成本地底座，让**任意模型**（Ollama/vLLM 本地模型、Qwen、DeepSeek、Claude、GPT、Gemini 等）都能即插即用地操控 macOS，并在熟悉流程上比人快。

```
S0 脚本直达   (~10-80ms, 0截图) macOS 高置信单意图自动识别：URL/音量/深色模式/剪贴板/通知/Finder/mdfind/媒体控制
L0 技能回放   (~50-150ms 定位)  成功轨迹编译成多锚点技能：AX 签名 → OCR 文字 → 图像模板 + 相对位置校验
L1 本地定位   (~20-400ms)       AX 树 / Vision OCR / 本地小 VLM 并行竞速 + 编号 SoM + AX 吸附
L2 任意模型   (云端或本地均可)  标准 Function Calling（自动降级 JSON）+ 滑动视觉窗口 + App 脚本能力注入 + 循环防卡死自愈
```

每一步都会执行：**安全检查 → 脚本直达 / 定位 → 执行（优先脚本/控件接口 > 快捷键 > 键鼠）→ 帧差分等待 → 验证预期结果**。

## 安装与权限

```bash
cd fastcua
uv sync
uv run fastcua doctor --prompt     # 检查权限、显示器缩放，并测一遍感知各环节的耗时
```

需要给**运行它的终端**（Terminal / iTerm / VS Code）授予以下权限，授权后重启终端：
- 系统设置 → 隐私与安全性 → **屏幕录制**
- 系统设置 → 隐私与安全性 → **辅助功能**
- （可选）**输入监控**：启用全局急停快捷键 `ctrl+alt+cmd+k`
- （可选）**自动化**：允许通过 `osascript` 控制 System Events 或目标应用

## 三种模型无关的接入方式

### 方式 1：多模态 MCP Server（任意 MCP 客户端零代码接入）

`fastcua mcp` 通过 stdio 暴露 `fastcua_observe`、`fastcua_act`、`fastcua_replay`、`fastcua_locate`、`fastcua_probe`、`fastcua_skills`、`fastcua_run`，并在截图时**直接内联返回 MCP `image` 图片块 + AX/diff 文本 + 当前 App 的脚本能力提示**，任何支持 MCP 的宿主（Claude Desktop、Cursor、Gemini CLI、OpenCode 或自研 Agent）接上即可直接“看见并操作屏幕”，无需配置 `FASTCUA_PLANNER_MODEL`（完整示例见 [`examples/mcp_claude_desktop.json`](examples/mcp_claude_desktop.json)）：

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

### 方式 2：模型无关 Python SDK（接入任意自定义 Agent 循环）

完整可运行示例见 [`examples/openai_agent_loop.py`](examples/openai_agent_loop.py)：

```python
from fastcua import ComputerUseToolkit

kit = ComputerUseToolkit(allow_shell=False)

# 一键导出对应格式的工具定义，接任何模型：
tools_openai    = kit.openai_tools()      # OpenAI / Ollama / vLLM / LM Studio / DeepSeek / Qwen
tools_anthropic = kit.anthropic_tools()   # Claude
tools_gemini    = kit.gemini_tools()      # 任意 Gemini 模型（无需专有 CUA API）

# 执行工具调用并直接转成对应模型的消息块（自动带回内联截图）：
res = kit.execute("fastcua_observe", {"som": True})
messages.extend(res.to_openai_messages(tool_call_id="call_1"))
```

### 方式 3：独立自主运行（`fastcua run`，接入任意 OpenAI 兼容模型）

L2 规划器默认使用标准 **Function Calling**（如果本地模型/服务端不支持 `tools`，会自动降级为 JSON 模式），内置**滑动视觉窗口**（仅保留最近 2 轮截图防 token 膨胀）、**AX 增量差分**、**macOS 脚本能力自动探测（AppleScript / JXA / CDP）**与**重复失败自动升级全量 SoM 纠错**：

```bash
# 任意 OpenAI 兼容接口均可（本地 Ollama / vLLM / DashScope / DeepSeek / OpenRouter...）
export FASTCUA_PLANNER_BASE_URL=http://localhost:11434/v1
export FASTCUA_PLANNER_API_KEY=ollama
export FASTCUA_PLANNER_MODEL=qwen2.5vl:7b

# 可选：控制规划协议、脚本自动识别与上下文窗口
export FASTCUA_PLANNER_MODE=auto          # auto（优先 tool calling，不支持自动降级 json）| tools | json
export FASTCUA_MAX_VISION_TURNS=2         # 滑动窗口保留的最近截图轮数
export FASTCUA_AUTO_SCRIPT=1              # 默认开启：macOS 脚本自动识别 + App AppleScript/JXA 探测
export FASTCUA_ALLOW_SHELL=0              # 设为 1 或传 --allow-shell 开启任意 Shell 命令执行

# 可选：L1 本地 VLM 定位器（不配就只用 AX + OCR + SoM）
export FASTCUA_GROUNDER_BASE_URL=http://localhost:11434/v1
export FASTCUA_GROUNDER_MODEL=qwen2.5vl:3b
export FASTCUA_GROUNDER_COORD_MODE=auto   # 自动识别 ui-tars / qwen2.5-vl / qwen3-vl / seeclick
```

## 常用 CLI 命令

```bash
# 观察当前窗口（--som 给无标签图标打编号，--som-all 给全部可交互控件打编号，--diff 仅输出变化）
uv run fastcua observe --som
uv run fastcua observe --som-all --diff

# 探测任务是否可直接脚本化，以及目标 App 的 AppleScript/JXA/CDP 能力
uv run fastcua probe "把音量调到 30%"
uv run fastcua probe --app Safari

# 调试 L1 定位
uv run fastcua locate "保存" --delay 3 --move

# 独立执行任务（单意图自动走 S0 脚本直达，复杂任务走 L2 并在成功后保存为 L0 技能）
uv run fastcua run "开启深色模式"
uv run fastcua run "在备忘录里新建一条笔记，内容是 买牛奶" --delay 2

# 关闭自动脚本或开启混合 GUI + Shell 模式
uv run fastcua run "整理桌面上的截屏到 screenshots 文件夹" --allow-shell
uv run fastcua run "开启深色模式" --no-auto-script

# 参数化任务：换参数直接命中 L0 技能（支持自动抽参和模糊匹配，无需每次手写 -p）
uv run fastcua run "在 Safari 搜索 天气预报" -p q=天气预报
uv run fastcua run "在 Safari 搜索 股票行情"

# 浏览器 CDP 直连（需以 --remote-debugging-port=9222 启动 Chrome/Edge/Arc/Brave）
uv run fastcua cdp tabs
uv run fastcua cdp dom
uv run fastcua cdp click --text "Sign in"

# 生成单页 HTML 可视化回放报告 & 运行内置评测集
uv run fastcua report
uv run fastcua bench

uv run fastcua skills list | clear | rm <key>
```

- 自定义 S0 脚本规则：可选在 `~/.fastcua/script_rules.json` 中配置正则 → AppleScript/Shell 映射，命中即 0 截屏、0 Token 直达（模板见 [`examples/custom_script_rules.json`](examples/custom_script_rules.json)）。
- 每次运行的日志在 `~/.fastcua/runs/<时间戳>/`：`steps.jsonl` 记录每一步走的层级、定位来源和各环节耗时，可用 `fastcua report` 一键生成可视化时间线。
- 跨平台后端抽象位于 `src/fastcua/backends/`（`MacOSBackend` + `WindowsBackend` PowerShell/Win32 适配层）。

## 安全刹车与边界

完整安全边界与权限说明见 [`SECURITY.md`](SECURITY.md)：

- 把鼠标甩到**屏幕左上角**：立即中止
- `ctrl+alt+cmd+k`（需要“输入监控”权限）或 `Ctrl-C`：中止
- 检测到**用户在动键鼠**：自动暂停，空闲后继续
- 删除、发送、支付、提交、高危 AppleScript（清空废纸篓、提权等）、高危 CDP（读取 cookie/storage、`javascript:` 跳转）及高危 Shell 命令（`rm -rf`、`sudo`、`curl | sh` 等）会强制要求确认（`--yes-dangerous` 可关闭）；`applescript` 内的 `do shell script` 在未开启 `--allow-shell` 时默认禁止

## 开源协议

基于 [MIT License](LICENSE) 开源。
