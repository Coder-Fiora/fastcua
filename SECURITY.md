# Security Policy

`fastcua` controls real macOS desktop applications through Accessibility APIs, synthetic input events (`CGEvent`), AppleScript/JXA (`osascript`), Chromium DevTools Protocol (CDP), and optional shell execution. Please review the security boundaries below before running autonomous agents on a personal or work machine.

## Required macOS Permissions

`fastcua` operates strictly within the permissions granted to the host terminal or IDE:

| Permission | Purpose | Required? |
| --- | --- | --- |
| **Screen Recording** | Capture window/screen frames for Vision OCR, SoM overlays, and VLM observation | Yes (for L1/L2) |
| **Accessibility** | Read the macOS AX UI tree and dispatch synthetic mouse/keyboard events | Yes |
| **Input Monitoring** | Listen for the global emergency kill hotkey (`ctrl+alt+cmd+k`) and live user HID activity | Optional (Recommended) |
| **Automation** | Allow `osascript` to communicate with System Events or scriptable apps | Optional (for S0/AppleScript) |

## Built-In Safety Brakes

1. **Top-Left Corner Fail-Safe**: Moving the cursor to the top-left corner of the primary display immediately aborts execution.
2. **Global Kill Switch**: Pressing `ctrl+alt+cmd+k` (with Input Monitoring enabled) or `Ctrl-C` in the terminal terminates the active run.
3. **Human-in-the-Loop Auto-Pause**: When live user mouse/keyboard activity is detected, `fastcua` pauses automatically until input is idle.
4. **Shell Execution Disabled by Default**: Arbitrary shell commands require explicitly setting `FASTCUA_ALLOW_SHELL=1` or passing `--allow-shell`. Inside AppleScript, `do shell script` is also blocked unless `--allow-shell` is enabled.
5. **Dangerous Action Gates**: Destructive GUI actions (delete, send, pay, submit), privileged or destructive AppleScript (e.g., emptying Trash, administrator privileges), sensitive CDP operations (reading cookies/storage, `javascript:` URLs), and hazardous shell patterns (`rm -rf`, `sudo`, `curl | sh`, etc.) trigger an interactive confirmation prompt unless `--yes-dangerous` is explicitly passed.

## Background sessions

- **Window selection**. Check the window ID before sending input. An app can have several windows with the same title. A hidden or minimized target may return only read-only Accessibility data. Observe the restored window again before continuing.
- **Preview and stop**. Closing the preview with its close button stops the task. Exiting the client that opened the preview can leave the session running. Use `fastcua session status` to inspect it and `fastcua session stop` to end it.
- **VM access**. The VM agent can capture the guest screen and send input. Keep it on loopback and use an SSH tunnel for remote access. A non-loopback listener requires an authentication token. Keep `FASTCUA_VM_TOKEN` out of command history, logs and shared configuration.

## Best Practices for Running Autonomous Agents

- **Avoid `--yes-dangerous` in unattended runs** unless operating inside an isolated VM or dedicated test account.
- **Keep `--allow-shell` off** unless the task explicitly requires filesystem or CLI automation.
- **Review custom `~/.fastcua/script_rules.json` rules**: Regex capture groups are shell-quoted or AppleScript-escaped automatically, but avoid writing overly broad patterns that trigger unintended commands.
- **CDP Debugging Port (`9222`)**: Only start Chromium browsers with `--remote-debugging-port=9222` on localhost (`127.0.0.1`), and close the debugging profile when not in use.
- **Sensitive Screen Content**: When using cloud-hosted L2 planner models, screenshots of the active window are sent to your configured `FASTCUA_PLANNER_BASE_URL`. Close password managers, banking apps, and private keys before running cloud planners, or use a local model (Ollama / vLLM / LM Studio).

## Reporting a Vulnerability

If you discover a security vulnerability (such as a sandbox escape in the AppleScript/shell safety filter or an injection bug in custom script routing), please report it privately via GitHub Security Advisories rather than opening a public issue. Include reproduction steps and affected versions so a fix can be prepared before public disclosure.
