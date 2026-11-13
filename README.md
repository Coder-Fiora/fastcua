# fastcua — 分层极速 Computer Use Agent（macOS 第一版）

目标：让大部分操作**不经过大模型**，在熟悉的流程上比人快，在陌生界面上和熟练用户差不多快。

```
L0 技能回放   (~50-150ms 定位)  成功轨迹编译成多锚点技能：AX 签名 → OCR 文字 → 图像模板 + 相对位置校验
L1 本地定位   (~20-400ms)       AX 树 / Vision OCR / 本地小 VLM 并行竞速，高置信结果先到先用
L2 云端规划   (1-3s，只在需要时) 输出“语义步骤 + 预期结果”，一次批量给出多步，不输出坐标
```

每一步都会执行：**安全检查 → 定位 → 执行（优先控件接口 > 快捷键 > 键鼠）→ 帧差分等待 → 验证预期结果**。

## 安装

```bash
cd ~/fastcua
uv sync
uv run fastcua doctor --prompt     # 检查权限、显示器缩放，并测一遍感知各环节的耗时
```

需要给**运行它的终端**（Terminal / iTerm / VS Code）授予以下两项权限，授权后重启该终端：
- 系统设置 → 隐私与安全性 → **屏幕录制**
- 系统设置 → 隐私与安全性 → **辅助功能**
- （可选）**输入监控**：启用全局急停快捷键 `ctrl+alt+cmd+k`

## 配置模型（任意 OpenAI 兼容接口）

```bash
# L2 规划器（必填）：任何能看图、能输出 JSON 的强模型
export FASTCUA_PLANNER_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
export FASTCUA_PLANNER_API_KEY=sk-...
export FASTCUA_PLANNER_MODEL=qwen-vl-max          # 或 gpt-4.1 / gemini-2.5-flash（OpenAI 兼容端点）...

# L1 本地 VLM 定位器（可选，不配就只用 AX + OCR）
export FASTCUA_GROUNDER_BASE_URL=http://localhost:11434/v1    # Ollama / vLLM / LM Studio
export FASTCUA_GROUNDER_MODEL=qwen2.5vl:3b
export FASTCUA_GROUNDER_COORD_MODE=abs            # Qwen2.5-VL 用 abs（图像像素坐标）；UI-TARS / Qwen3-VL 用 rel1000
```

## 使用

```bash
# 调试 L1 定位：3 秒内切到目标窗口，看能不能找到“保存”、耗时多少、走的哪一路
uv run fastcua locate "保存" --delay 3 --move

# Agent 协同模式（无需配置 FASTCUA_PLANNER_MODEL，适合由 Antigravity / 外部调度器驱动）
uv run fastcua observe
uv run fastcua act '[{"action":"open_app","text":"Safari"},{"action":"hotkey","keys":["cmd","l"]},{"action":"type","text":"https://www.google.com"},{"action":"hotkey","keys":["return"]}]'
uv run fastcua replay "打开 Safari 搜索 gpt" -p q=claude

# 执行任务（第一次走 L2；成功后自动保存为 L0 技能；也可用 --steps 直接传入动作序列）
uv run fastcua run "在备忘录里新建一条笔记，内容是 买牛奶" --delay 2

# 参数化：同一流程换参数也能命中 L0 技能
uv run fastcua run "在 Safari 搜索 天气预报" -p q=天气预报
uv run fastcua run "在 Safari 搜索 股票行情" -p q=股票行情   # 直接回放，不调用大模型

uv run fastcua skills list | clear | rm <key>
```

每次运行的日志在 `~/.fastcua/runs/<时间戳>/`：`steps.jsonl` 记录每一步走的层级、定位来源和各环节耗时，另有截图。

## 安全刹车
- 把鼠标甩到**屏幕左上角**：立即中止
- `ctrl+alt+cmd+k`（需要“输入监控”权限）或 `Ctrl-C`：中止
- 检测到**用户在动键鼠**：自动暂停，空闲 1.5 秒后继续
- 删除、发送、支付、提交等**高危操作**会在终端里要求确认（`--yes-dangerous` 可关闭）

## 已实现的提速设计
| 设计 | 位置 |
|---|---|
| Frame 统一管理坐标映射（Retina、多屏负坐标、窗口裁剪、缩放） | `geometry.py` |
| 只截取激活窗口；mss 每线程一个实例 | `capture.py` |
| 用帧差分代替 sleep：统计变化像素数（小文字变化也能检测到）+ 遮罩 + 超时 | `stability.py` |
| AX 树带节点数和时间预算、跳过屏幕外子树、Electron 无障碍开关、AXPress / AXValue 直接控制 | `ax.py` |
| 原生 Vision OCR（走神经引擎、子串精确定位框、启动预热） | `ocr.py` |
| AX / OCR / VLM 竞速，VLM 对冲请求（120ms 内没有高置信结果才启动） | `grounding.py` |
| 感知结果按帧缓存；验证时的截图同时预取下一步要用的 AX / OCR | `grounding.Perception` |
| CGEvent 直接注入：鼠标瞬移、Unicode 输入绕过输入法、长文本粘贴并恢复剪贴板 | `actions.py` |
| 语义步骤协议 + 批量动作 + 预期结果验证；失败只在“画面没变化”时重试，避免重复触发 | `plan.py` / `agent.py` |
| L0 多锚点技能、参数化、失败自动降级到 L2 | `skills.py` |
| HTTP keep-alive、定位输出只有几个 token | `vlm.py` |

## 第一版的已知限制 / 下一步
- 只支持 macOS（Windows 版需要把 UIA + dxcam + SendInput 实现成同样的接口）
- AX 树查询目前在 Python 线程里串行执行；超大的控件树建议后续改用 AXObserver 事件或原生扩展
- 系统事件驱动的等待（AXObserver 通知）还没接入，目前全靠帧差分
- 还没做本地 GUI 定位小模型的微调和蒸馏管线（日志里已有训练所需的数据：截图 + 目标描述 + 点击坐标）
- macOS 新版本上 mss 底层用的 CGWindowListCreateImage 已被标记弃用，后续可改为 ScreenCaptureKit 流式采集
